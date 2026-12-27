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


def install():
    from vllm.distributed.parallel_state import GroupCoordinator

    previous = GroupCoordinator.all_reduce

    @wraps(previous)
    def reduce(group, input_):
        global pending, calls
        if pending is None:
            return previous(group, input_)
        owner, value = pending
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
    if mode in tp_modes.FLOAT:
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

        mlp_panel.tp(result, bits, g, group, mode)
    pending = (group, result)
    ready += 1
    return result
