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
peer_slots = None
full_index = None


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


def buffers(layer, idx, rank, pg, stream=False):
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
        for x in local:
            assert x.is_contiguous() and x.size(0) == 128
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
        seq_panel.pre(args, (ec, es, v, q, s, down, ix), w, seq, left, right, True)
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


def products(layer, codes, scales, ids, idx, stream=False, verify=None, mode="seq48"):
    global visits
    from vllm.distributed import get_tp_group

    g = get_tp_group()
    rank = g.rank_in_group
    assert g.world_size == 2 and rank == torch.cuda.current_device()
    left, right = buffers(layer, idx, rank, g.device_group, stream)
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
    visits += 1
    if mode in tp_modes.OWNER:
        global full_index
        import owner_split

        if full_index is None:
            full_index = torch.arange(128, device=codes.device, dtype=torch.int32)
        parts = (left, right)
        inspect = verify is not None
        result = owner_split.run(
            _pair_for(g),
            codes,
            scales,
            ids,
            parts[rank],
            parts[1 - rank],
            full_index,
            1,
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
            equal_weight_scale_layers=sorted(verified_scale),
            free=int(free),
            total=int(total),
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak=torch.cuda.max_memory_allocated(),
        )
        (Path("/reports") / f"seq-r{rank}.json").write_text(json.dumps(row))
        print("SEQUENCE WEIGHTS", row, flush=True)
    ready = visits = 0
