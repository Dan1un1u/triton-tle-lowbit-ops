"""Opt-in only. Keep the TP group and its original SUM and exchange packed bytes.

The projection must be followed immediately by the TP reduction of its actual
return value. Never redirect an arbitrary same-size collective on another tensor.
"""

from functools import wraps

import tp_codec as tc


import tp_modes

pending = None
checked = False
calls = 0
ready = 0
packet_unit = None
packet_reads = 0
packet_skips = 0
packet_start = 0
packet_captures = 0
packet_skips_captured = 0


def install():
    from vllm.distributed.parallel_state import GroupCoordinator

    previous = GroupCoordinator.all_reduce

    @wraps(previous)
    def reduce(group, input_):
        global pending, calls, packet_skips, packet_skips_captured
        if pending is None:
            return previous(group, input_)
        owner, value, kind = pending
        if (
            owner is not group
            or value.data_ptr() != input_.data_ptr()
            or value.shape != input_.shape
            or value.dtype != input_.dtype
        ):
            raise RuntimeError(
                "unexpected tensor between expert output and its original TP sum"
            )
        pending = None
        if kind == "packet":
            import torch

            packet_skips += 1
            if torch.cuda.is_current_stream_capturing():
                packet_skips_captured += 1
        else:
            calls += 1
        return input_

    GroupCoordinator.all_reduce = reduce


def begin():
    global calls, ready
    if pending is not None:
        raise RuntimeError("unconsumed TP output at begin")
    calls = 0
    ready = 0


def done(expected=192):
    assert pending is None and calls == ready == expected, (calls, ready)


def fused(down, weights, mode, panel=False):
    global pending, checked, ready
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    if group.world_size != 2 or pending is not None:
        raise RuntimeError("exactly two TP ranks and one immediate sum required")
    if not checked:
        tc.check_bytes(group.rank_in_group, down.device, group.all_reduce)
        checked = True
    if mode in tp_modes.COLUMNS:
        bits, g = tp_modes.COLUMN_EXP[mode], 32
        result = down.execute(group, weights, tp_modes.COLUMNS[mode], bool(panel), bits)
    elif mode in tp_modes.SEQUENCE:
        import seq_path

        result = seq_path.combine(down, weights, group, mode)
        bits, g = 2, 32
    elif mode == tp_modes.STRIPED:
        import stripe
        import tp_float as fp

        bits, g = 2, 32
        buf = stripe.encode(down, weights, None, 256, 6)
        result = fp.receive(buf, group.all_reduce(buf), 2, 32)
    elif mode == tp_modes.NINE:
        import tp_nine

        bits, g = 2, 32
        result = tp_nine.run(down, weights, g, group.all_reduce)
    elif mode in tp_modes.FLOAT:
        import tp_float as fp

        bits, g = tp_modes.FLOAT[mode]
        result = fp.run(down, weights, bits, g, group.all_reduce)
    elif mode in tp_modes.BITPLANE:
        import tp_precision as mp

        bits, g, s = tp_modes.BITPLANE[mode]
        result = mp.run(down, weights, bits, g, s, group.all_reduce)
    else:
        bits, g = tp_modes.BASIC[mode]
        result = tc.compressed_sum(down, weights, bits, g, group.all_reduce)
    if panel:
        import mlp_panel

        if mode in tp_modes.SEQUENCE:
            import seq_panel

            seq_panel.endpoint(result, group, mode not in tp_modes.PLAIN)
        else:
            mlp_panel.tp(result, bits, g, group, mode)
    pending = (group, result, "prefill")
    ready += 1
    return result


def prepare_packet():
    global packet_unit
    if packet_unit is not None:
        return
    import ctypes as C
    import torch
    from vllm.distributed import get_tp_group
    from peer_combine import Pair, require
    from decode_packet import Endpoint

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("TP endpoint must be initialized before graph capture")
    group = get_tp_group()
    assert group.world_size == 2 and torch.cuda.device_count() == 2
    pair = Pair(group.device_group, words=4096)
    rank = torch.cuda.current_device()
    assert rank == pair.rank == group.rank_in_group
    support = C.c_int()
    require(pair.lib.cudaDeviceGetP2PAttribute(C.byref(support), 3, rank, 1 - rank))
    assert support.value == 1
    # JIT can differ substantially in time between workers. Discard this state.
    warm = Endpoint(pair, 64, 1, 16384, "push_twoatomic")
    x = torch.full((8, 2048), rank + 1, device=pair.device, dtype=torch.bfloat16)
    wt = torch.full((1, 8), 0.125, device=pair.device, dtype=torch.float32)
    warm.run(x, wt)
    torch.cuda.synchronize()
    torch.distributed.barrier(group=pair.group)
    unit = Endpoint(pair, 64, 1, 16384, "push_twoatomic")
    y = unit.run(x, wt, setup=True)
    status = unit.report()
    mismatch = int((y != 3).sum().item())
    problems = torch.tensor(
        [int(bool(mismatch or status["timeouts"]))],
        device=pair.device,
        dtype=torch.int32,
    )
    torch.distributed.all_reduce(problems, group=pair.group)
    if problems.item():
        raise RuntimeError("TP setup failed, local status=" + str((mismatch, status)))
    packet_unit = unit


def packet(down, weights, panel=False, profile=False):
    global pending, packet_reads, packet_captures
    import torch
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    assert group.device_group is packet_unit.pair.group and pending is None
    if profile:
        from mlp_scopes import transition

        transition("reduce", True)
    value = packet_unit.run(down, weights)
    if profile:
        transition("reduce", False)
    packet_reads += 1
    if torch.cuda.is_current_stream_capturing():
        packet_captures += 1
        if panel:
            import mlp_panel
            import decode_packet

            mlp_panel.ready(down, decode_packet.local(down, weights), value)
    pending = (group, value, "packet")
    return value


def packet_epoch():
    assert pending is None and packet_skips == packet_reads
    assert packet_skips_captured == packet_captures == 48, (
        packet_skips_captured,
        packet_captures,
    )
    info = packet_unit.report()
    if info["least"] != info["most"] or info["timeouts"]:
        raise RuntimeError("invalid TP sequence: " + str(info))
    return info["least"]


def begin_packet():
    global packet_start
    packet_start = packet_epoch()


def finish_packet():
    delta = packet_epoch() - packet_start
    if delta != 127 * 48:
        raise RuntimeError("wrong Decode TP count " + str(delta))
    return dict(captured=packet_captures, exchanges=delta, timeouts=0)
