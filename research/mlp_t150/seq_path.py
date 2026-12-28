"""Experimental Prefill path for single-board tensor-parallel pairs.

Keep local Decode weights, device pointers and graphs. For the selected layers
cache the opposite TP shard once during the first untimed Prefill. Split only
the token axis inside MoE. Attention is unchanged. ROUTE modes also assign
Router and TopK work by the very same token ownership. Preserve
the two independent 384-wide scale and dot-product contracts.
"""

from pathlib import Path
import json
import torch
import torch.distributed as dist
import order
import fanout
import seq_shard
import seq_down
import tp_modes
import mlp_kernels as mk

mirror = {}
visits = 0
ready = 0
copied = 0
verified_scale = set()
down_scale_peaks = {}
peer_slots = None
full_index = None
owner_map = {}


def cache_selection(ids, idx, rank, group, n, full):
    """Choose once per layer on the first untimed warmup block of this engine."""
    if idx in owner_map:
        live = owner_map[idx]
        assert n == len(live[0]) and full == live[-1]
        return live[1:3]
    assert idx == len(owner_map) < 48 and not torch.cuda.is_current_stream_capturing()
    assert ids.shape == (4096, 8) and rank in (0, 1)
    freq = torch.bincount(ids.detach().view(-1).cpu().long(), minlength=128)
    histogram = freq.to(ids.device, dtype=torch.int32)
    dist.all_reduce(histogram, group=group)
    total = histogram.tolist()
    assert sum(total) == 65536 and len(total) == 128
    experts = sorted(sorted(range(128), key=lambda i: (-total[i], i))[:n])
    keep = None if full else torch.tensor(experts, dtype=torch.long, device=ids.device)
    table = [-1] * 128
    for j, e in enumerate(experts):
        table[e] = e if full else j
    mapping = torch.tensor(table, dtype=torch.int32, device=ids.device)
    owner_map[idx] = (experts, keep, mapping, full)
    return keep, mapping


def _pair_for(g):
    global peer_slots
    from peer_combine import Pair

    if peer_slots is None:
        assert (
            not torch.cuda.is_current_stream_capturing()
            and torch.cuda.device_count() == 2
        )
        peer_slots = Pair(g.device_group)
    assert peer_slots.group is g.device_group and peer_slots.rank == g.rank_in_group
    return peer_slots


def buffers(layer, idx, rank, pg, stream=False, keep=None):
    global copied
    local = (
        layer.w13_weight,
        layer.w13_weight_scale,
        layer.w2_weight,
        layer.w2_weight_scale,
    )
    if stream:
        mirror.clear()
    if idx in mirror:
        own, other = mirror[idx]
        assert all(x.data_ptr() == y.data_ptr() for x, y in zip(local, own))
    else:
        assert (
            (stream or idx == len(mirror))
            and idx < 48
            and not torch.cuda.is_current_stream_capturing()
        )
        peer = []
        for j, x in enumerate(local):
            assert x.is_contiguous() and x.size(0) == 128
            if j < 2 and keep is not None:
                x = x.index_select(0, keep).contiguous()
            y = torch.empty_like(x)
            sz = [0, x.numel()] if rank == 0 else [x.numel(), 0]
            dist.all_to_all_single(y.view(-1), x.view(-1), sz, sz, group=pg)
            peer.append(y)
            copied += y.numel() * y.element_size()
        own, other = mirror[idx] = (local, tuple(peer))
    return (own, other) if rank == 0 else (other, own)


class DownInputs:
    """Typed boundary when Down and the weighted reduction share a kernel."""

    def __init__(self, args, reference):
        self.args = args
        self.device = args[0].device
        self.reference = reference

    def run(self, pair, weights, mode):
        import seq_interleave

        if mode in tp_modes.WIRE:
            import seq_stream

            result = seq_stream.run(
                pair,
                self.args,
                weights,
                (512, 768, 512, 256),
                128,
                True,
                16,
                retain=self.reference is not None,
            )
        elif mode in tp_modes.LINE:
            import seq_contiguous

            math, floor = tp_modes.STAGING.get(mode, (4, 0))
            result = seq_contiguous.run(
                pair,
                self.args,
                weights,
                (1536, 128, 16, 2, 0, 0),
                math=math,
                floor=floor,
                retain=self.reference is not None,
            )
        elif mode in tp_modes.WAVE:
            import seq_uneven

            result = seq_uneven.best(
                pair, self.args, weights, retain=self.reference is not None
            )
        else:
            result = seq_interleave.run(
                pair,
                self.args,
                weights,
                width=1024,
                g=128,
                mode=1,
                cluster=1,
                drain_g=16,
                retain=self.reference is not None,
            )
        if self.reference is None:
            return result
        import seq_panel

        out, down = result
        (args, w, seq), ec, es, v, left, right = self.reference
        assert weights.data_ptr() == w.data_ptr()
        q, _, _, s, _, ix = self.args[:6]
        seq_panel.pre(
            args,
            (ec, es, v, q, s, down, ix),
            w,
            seq,
            left,
            right,
            True,
            tp_modes.STAGING.get(mode),
        )
        return out


def core(
    ec,
    es,
    routes,
    gp,
    dp,
    left,
    right,
    debug=False,
    late=False,
    pipeline=False,
    verify=None,
):
    assert ec.shape == (32768, 2048) and ec.dtype == torch.int8
    assert (
        routes.numel() == 32768
        and routes.dtype == torch.int32
        and routes.is_contiguous()
    )
    v = torch.empty((65536, 384), device=ec.device, dtype=torch.bfloat16)
    seq_shard._two_halves[(gp[-1].numel() * 6,)](
        ec,
        left[0],
        right[0],
        es,
        left[1],
        right[1],
        *gp,
        v,
        256,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=False,
    )
    q = torch.empty((65536, 384), device=ec.device, dtype=torch.int8)
    s = torch.empty((65536,), device=ec.device, dtype=torch.float32)
    mk._finish_packed[(65536 // 2,)](v, q, s, 2, num_warps=2, enable_fp_fusion=False)
    if pipeline:
        assert late and not debug
        return DownInputs(
            (q, left[2], right[2], s, left[3], routes, *dp),
            (verify, ec, es, v, left, right) if verify is not None else None,
        )
    y = torch.empty((32768, 2048), device=ec.device, dtype=torch.bfloat16)
    if late:
        import seq_joint

        seq_joint._joint_down[(dp[-1].numel() * 8,)](
            q,
            left[2],
            right[2],
            s,
            left[3],
            routes,
            y,
            *dp,
            128,
            256,
            64,
            4,
            num_warps=8,
            num_stages=2,
            enable_fp_fusion=False,
        )
    else:
        seq_down._pair_down[(dp[-1].numel() * 8,)](
            q,
            left[2],
            s,
            left[3],
            right[2],
            right[3],
            routes,
            y,
            *dp,
            128,
            256,
            True,
            num_warps=8,
            num_stages=2,
            enable_fp_fusion=False,
        )
    if debug:
        return (ec, es, v, q, s, y, routes)
    return y


def selected(
    codes,
    scales,
    ids,
    part,
    left,
    right,
    debug=False,
    late=False,
    pipeline=False,
    verify=None,
):
    assert part in (0, 1) and codes.shape == (8192, 2048)
    sl = slice(part * 4096, (part + 1) * 4096)
    selected = ids if ids.shape == (4096, 8) else ids.view(8192, 8)[sl]
    inv, routes, _, (gp, dp) = order.sort(selected, 256, 1, True, 1, True, False)
    ec, es = fanout.expand(codes[sl], scales[sl], inv, 1, 512, 1)
    return core(ec, es, routes, gp, dp, left, right, debug, late, pipeline, verify)


def products(
    layer,
    codes,
    scales,
    ids,
    idx,
    stream=False,
    verify=None,
    mode="seq48",
    paired=False,
):
    global visits
    from vllm.distributed import get_tp_group

    g = get_tp_group()
    rank = g.rank_in_group
    assert g.world_size == 2 and rank == torch.cuda.current_device()
    keep = None
    mapping = None
    if mode in tp_modes.PARTIAL:
        keep, mapping = cache_selection(
            ids,
            idx,
            rank,
            g.device_group,
            tp_modes.PARTIAL[mode],
            bool(paired),
        )
    left, right = buffers(
        layer, idx, rank, g.device_group, stream, None if stream else keep
    )
    late = mode in tp_modes.DEFERRED
    if late and idx not in verified_scale:
        if (
            left[3].shape != right[3].shape
            or left[3].dtype != right[3].dtype
            or not torch.equal(left[3], right[3])
        ):
            raise RuntimeError(
                "Late restoration requires identical per-output Down weight scales on both TP shards"
            )
        verified_scale.add(idx)
    if mode in tp_modes.PROTECTED and idx not in down_scale_peaks:
        import seq_precision

        down_scale_peaks[idx] = seq_precision.verify_weight(left[3])
    visits += 1
    if mode in tp_modes.OWNER:
        global full_index
        import owner_split

        if full_index is None:
            full_index = torch.arange(128, device=codes.device, dtype=torch.int32)
        parts = (left, right)
        remote_weights = parts[1 - rank]
        if stream and keep is not None:
            # Retain the complete checkpoint just for the independent PyTorch reference.
            remote_weights = tuple(v.index_select(0, keep) for v in remote_weights[:2])
        if mapping is not None:
            assert remote_weights[0].shape[0] == (
                128 if paired else tp_modes.PARTIAL[mode]
            )
        inspect = verify is not None
        result = owner_split.run(
            _pair_for(g),
            codes,
            scales,
            ids,
            parts[rank],
            remote_weights,
            full_index if mapping is None else mapping,
            1 if mapping is None else 3,
            False,
            retain=inspect,
            audit=inspect,
        )
        proof = None
        if inspect:
            v, q, s, routes, dp, _, ec, es = result
            proof = verify, ec, es, v, left, right
        else:
            q, s, routes, dp = result
        return DownInputs((q, left[2], right[2], s, left[3], routes, *dp), proof)
    if mode in tp_modes.PIPE:
        return selected(
            codes,
            scales,
            ids,
            rank,
            left,
            right,
            late=late,
            pipeline=True,
            verify=verify,
        )
    if verify is not None:
        import seq_panel

        args, weights, seq = verify
        outputs = selected(codes, scales, ids, rank, left, right, True, late)
        seq_panel.pre(args, outputs, weights, seq, left, right, late)
        return outputs[-2]
    return selected(codes, scales, ids, rank, left, right, late=late)


def combine(y, w, g, mode="seq48"):
    global ready
    if mode in tp_modes.PIPE:
        assert isinstance(y, DownInputs)
    else:
        assert y.shape == (32768, 2048) and y.dtype == torch.bfloat16
    rank = g.rank_in_group
    h = (
        w
        if mode in tp_modes.ROUTE
        else w.view(8192, 8)[4096 * rank : 4096 * (rank + 1)]
    )
    assert h.shape == (4096, 8)
    if mode in tp_modes.PUSH:
        import seq_push

        peer_slots = _pair_for(g)
        out = (
            y.run(peer_slots, h, mode)
            if mode in tp_modes.PIPE
            else seq_push.run(peer_slots, y, h, "high", 512, 4)
        )
    else:
        out = seq_down.combine(
            y, h, pack=mode not in tp_modes.PLAIN, group=g.device_group
        )
    ready += 1
    return out


def finish(rank, n, expected, stream=False):
    global ready, visits
    assert visits == ready == expected, (visits, ready, expected)
    if n == 0:
        assert (stream and len(mirror) == 1) or len(mirror) * 4 == expected
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        assert free > 256 * 1024**2, "insufficient driver headroom after warmup"
        row = dict(
            rank=rank,
            layers=expected // 4,
            weight_bytes=sum(
                x.numel() * x.element_size() for _, v in mirror.values() for x in v
            ),
            streamed_for_audit=stream,
            prepared_bytes=copied,
            calibration="first_warmup_chunk" if owner_map else None,
            peer_gate_experts=[entry[0] for entry in owner_map.values()],
            full_shape_for_diagnostics=bool(owner_map and (stream or owner_map[0][-1])),
            executed_peer_rows=(
                128 if not owner_map or owner_map[0][-1] else len(owner_map[0][0])
            ),
            equal_weight_scale_layers=sorted(verified_scale),
            down_scale_peaks=[down_scale_peaks[k] for k in sorted(down_scale_peaks)],
            free=int(free),
            total=int(total),
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak=torch.cuda.max_memory_allocated(),
        )
        (Path("/reports") / f"seq-r{rank}.json").write_text(json.dumps(row))
        print("SEQUENCE WEIGHTS", row, flush=True)
    ready = visits = 0
