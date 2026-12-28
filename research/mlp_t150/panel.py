"""Untimed all-layer audit on natural physical requests, retaining metrics only."""

import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import mlp_reference as ref
import rounding


out = Path("/reports")
prefill = []
decode = []
cache = []
active = []
snapshots = []
pending = []
rank = -1
checking = False
local_target = []


def begin(r, n):
    global rank, checking
    rank = r
    checking = n == 2


def install():
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeSparseMoeBlock

    ctor = Qwen3MoeSparseMoeBlock.__init__

    def save(module, args, result):
        logits = result[0] if isinstance(result, tuple) else result
        if args[0].shape == (8192, 2048) and checking:
            if logits.shape == (4096, 128):
                full = F.linear(args[0], module.weight)
                assert bits(full.narrow(0, rank * 4096, 4096), logits) == 0
                active.append(full)
            else:
                active.append(logits)
        elif args[0].shape == (1, 2048) and torch.cuda.is_current_stream_capturing():
            pending.append(
                dict(logits=logits.clone(), x=args[0].clone(), w=module.weight)
            )

    def init(self, *a, **kw):
        ctor(self, *a, **kw)
        self.gate.register_forward_hook(save)

    Qwen3MoeSparseMoeBlock.__init__ = init


def bits(a, b):
    return int(
        (
            a.contiguous().view(torch.uint8).flatten()
            != b.contiguous().view(torch.uint8).flatten()
        ).sum()
    )


def compare_routes(logits, weights, ids, ixf):
    original, idx = ixf.moe_topk_softmax(logits.float(), 8, renormalize=False)
    original = original / original.sum(-1, keepdim=True)
    prob = torch.softmax(logits.float(), dim=-1)
    order = torch.argsort(prob, dim=1, descending=True, stable=True)[:, :8]
    top = prob.gather(1, order)
    top = top / top.sum(-1, keepdim=True)
    return dict(
        frozen_ids=int((ids != idx).sum()),
        frozen_weight_bytes=bits(weights, original),
        torch_ids=int((ids != order).sum()),
        torch_weights_l2=ref.compare(weights, top),
    )


def save_rows():
    target = out / f"panel-r{rank}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            dict(rank=rank, pre=prefill, decode=decode, replays=len(snapshots)),
            allow_nan=False,
        )
    )
    tmp.replace(target)


def pre(args, outputs, weights, seq):
    """Reconstruct the original ordering separately for each real invocation."""
    from ixformer.inference import functions as ixf
    from qwen3_int8 import t150_moe as tm
    from qwen3_int8.int8_gemm import expert_row_tiles
    from portable.swiglu import swiglu_int8

    layer, codes, scales, ids, route_indices, dtype = args
    assert len(active) == 1 and len(prefill) == seq
    route = compare_routes(active.pop(), weights, ids, ixf)
    inv, routes, cnt, x, xs, q, s, y = outputs
    inv = inv.flatten()
    _, ix, sizes, _ = route_indices(ids, 128)
    ix = ix.flatten().contiguous()
    pos = inv[ix.long()].long()
    assert torch.equal(cnt.flatten(), sizes.flatten())
    assert torch.equal(routes.long()[pos], ix.long())
    ec, es = tm.expand_expert_input(codes, scales, ix, 8)
    g = tm.blocked_expert_gemm(
        ec,
        layer.w13_weight,
        es,
        layer.w13_weight_scale,
        expert_row_tiles(sizes, block_m=256),
        output_dtype=dtype,
        block_shape=tm.PREFILL_GATE_BLOCK_SHAPE,
        num_stages=tm.PREFILL_GATE_STAGES,
        num_warps=tm.PREFILL_GATE_WARPS,
        read_full_tiles=True,
        direct_tile_lookup=True,
        short_m=128,
    )
    oq, os = swiglu_int8(g)
    old = tm.blocked_expert_gemm(
        oq,
        layer.w2_weight,
        os,
        layer.w2_weight_scale,
        expert_row_tiles(sizes, block_m=128),
        output_dtype=dtype,
        block_shape=tm.PREFILL_DOWN_BLOCK_SHAPE,
        num_stages=1,
        output_routes=ix,
        read_full_tiles=True,
    )
    local_target.clear()

    def reduce(v):
        return ixf.moe_output_reduce_sum(
            input=v.view(8192, 8, 2048), topk_weight=weights, scaling_factor=1.0
        )

    result = reduce(y)
    local_target.append(reduce(old))
    sq, ss = q[pos], s[pos]
    diff = dict(
        x=bits(x[pos], ec),
        sx=bits(xs.flatten()[pos], es.flatten()),
        q=bits(sq, oq),
        s=bits(ss, os),
        down=bits(y, old),
        merged=bits(result, local_target[0]),
    )
    c = SimpleNamespace(
        codes=codes,
        scales=scales,
        weights=weights,
        routes=ix,
        sizes=sizes.cpu(),
        g=g,
        w13_weight=layer.w13_weight,
        w13_weight_scale=layer.w13_weight_scale,
        w2_weight=layer.w2_weight,
        w2_weight_scale=layer.w2_weight_scale,
    )
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        stats = ref.verify(
            c, variant=(sq, ss, y, result), fail=False, sink=local_target.append
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    stats.pop("expert_l2")
    local_target.append(result)
    prefill.append(
        dict(
            chunk=seq // 48,
            layer=seq % 48,
            rows=65536,
            experts=int((sizes != 0).sum()),
            diff_bytes=diff,
            routing=route,
            **stats,
        )
    )
    if seq % 8 == 7 or seq == 0:
        save_rows()
        print(
            "MLP AUDIT",
            rank,
            len(prefill),
            max(stats["relative_l2"].values()),
            flush=True,
        )


def tp(actual, f, g, group, mode):
    """Both control and references start from the same incoming tokens."""
    import tp_modes

    assert len(local_target) == 3 and checking
    baseline, reference, local = local_target
    clipped = []

    def endpoint(value):
        if mode in tp_modes.COLUMNS and (f == 8 or f < 0):
            return group.all_reduce(value.float()).bfloat16()
        if mode == tp_modes.NINE:
            import tp_nine

            return group.all_reduce(tp_nine.reference(value, g)).bfloat16()
        if (
            mode in tp_modes.FLOAT
            or mode == tp_modes.STRIPED
            or mode in tp_modes.COLUMNS
        ):
            import tp_reference

            data = tp_reference.float_reference(value, f, g)
            return group.all_reduce(data).bfloat16()
        if mode in tp_modes.BITPLANE:
            import tp_reference

            n, qgroup, width = tp_modes.BITPLANE[mode]
            term, excess = tp_reference.reference(value, n, qgroup, width)
            clipped.append(excess)
            return (group.all_reduce(term) * (1.0 / ((1 << (n - 1)) - 1))).bfloat16()
        v = value.float().reshape(-1, g)
        if f == 9:
            q, _ = ref.quant(v)
            p = q.float() * v.abs().amax(1, keepdim=True)
        else:
            e = v.abs().view(torch.int32) >> 23
            p = torch.where((e > 0) & (e.amax(1, keepdim=True) - e < 15), v, 0.0)
        z = group.all_reduce(p.view_as(value))
        if f == 9:
            z = z * (1.0 / 127.0)
        return z.bfloat16()

    def error(t):
        diff = (actual.float() - t.float()).norm(dim=1)
        n = t.float().norm(dim=1)
        per = diff / n.clamp_min(1e-30)
        return dict(
            l2=ref.compare(actual, t),
            worst=float(per.max()),
            row=int(per.argmax()),
            changed=int((actual != t).sum()),
        )

    agree = group.all_reduce(actual.float())
    status = dict(
        tp_nonidentical=int((actual.float() * 2 != agree).sum()),
        frozen=error(group.all_reduce(baseline)),
        uncompressed_candidate=error(group.all_reduce(local)),
        torch_local=error(endpoint(local)),
        torch_chain=error(endpoint(reference)),
        clipped=clipped,
    )
    prefill[-1]["tp"] = status
    local_target.clear()


def remember(layer, x, s, ids, p):
    if torch.cuda.is_current_stream_capturing():
        assert len(pending) == 1
        d = pending[0]
        d.update(
            layer=layer, codes=x.clone(), scales=s.clone(), ids=ids.clone(), p=p.clone()
        )


def hidden(g, q, s):
    if torch.cuda.is_current_stream_capturing():
        pending[0].update(g=g.clone(), q=q.clone(), s=s.clone())


def ready(y, o, peer=None):
    global fields
    if torch.cuda.is_current_stream_capturing():
        d = pending.pop()
        d.update(y=y.clone(), o=o.clone())
        if peer is not None:
            d["peer"] = peer.clone()
            if "peer" not in fields:
                fields += ("peer",)
        cache.append(d)


fields = ("x", "logits", "codes", "scales", "ids", "p", "g", "q", "s", "y", "o")


def record():
    if not checking:
        return
    assert len(cache) == 48 and len(snapshots) < 127 and not pending
    # Executed on the same stream after replay, before any next overwrite.
    snapshots.append({k: torch.stack([d[k] for d in cache]) for k in fields})


def original(x, w, s, sw, ids):
    from qwen3_int8 import t150_moe as tm

    op = getattr(tm._route_gemv_dot4, "original", tm._route_gemv_dot4)
    _, n, k = w.shape
    g = k == 2048
    b, wps = (2, 1) if g else (8, 2)
    y = torch.empty((8, n), device=x.device, dtype=torch.bfloat16)
    op[(n // b * 8,)](
        x,
        w,
        s,
        sw,
        ids,
        y,
        n,
        k,
        128,
        8,
        b,
        512 if g else 128,
        g,
        num_warps=wps,
        enable_fp_fusion=False,
    )
    return y


def projected(codes, weight, scales, sw, ids, broadcast):
    out = torch.empty(
        (len(ids), weight.size(1)), dtype=torch.bfloat16, device=codes.device
    )
    for e in sorted(set(ids.cpu().tolist())):
        rows = (ids == e).nonzero().flatten()
        take = rows // 8 if broadcast else rows
        out[rows] = ref.project(codes[take], weight[e], scales[take], sw[e])
    return out


def verify_decode(j, d, ixf):
    from portable.swiglu import swiglu_int8

    layer = cache[j]["layer"]
    w13, sw13 = layer.w13_weight, layer.w13_weight_scale
    w2, sw2 = layer.w2_weight, layer.w2_weight_scale
    logits = torch.cat([F.linear(xx, cache[j]["w"]) for xx in d.x.split(1)])

    def one(x, s, p, idx):
        g = original(x, w13, s, sw13, idx)
        q, qs = swiglu_int8(g)
        y = original(q, w2, qs, sw2, idx)
        z = ixf.moe_output_reduce_sum(
            input=y.view(1, 8, 2048), topk_weight=p, scaling_factor=1.0
        )
        return g, q, qs, y, z

    old = [
        torch.cat(o)
        for o in zip(
            *(
                one(x, s, p, i)
                for x, s, p, i in zip(
                    d.codes.split(1), d.scales.split(1), d.p.split(1), d.ids.split(1)
                )
            )
        )
    ]
    candidate = [d.g, d.q, d.s, d.y, d.o]
    ids = d.ids.flatten()
    gate = projected(d.codes, w13, d.scales, sw13, ids, True)
    q, s = ref.quant(ref.activate(gate))
    y = projected(q, w2, s, sw2, ids, False)
    ref_out = (
        (y.float().reshape(127, 8, 2048) * d.p.float()[:, :, None]).sum(1).bfloat16()
    )
    checks = {}
    for name, a, b, t in zip(
        ("g", "q", "s", "down", "merged"), candidate, old, (gate, q, s, y, ref_out)
    ):
        a = a.reshape_as(t)
        err = (a.float() - t.float()).reshape(len(t), -1).norm(dim=1)
        norm = t.float().reshape(len(t), -1).norm(dim=1)
        per = err / norm.clamp_min(1e-30)
        group_error = (a.float() - t.float()).reshape(127, -1).norm(dim=1)
        grouping_norm = t.float().reshape(127, -1).norm(dim=1)
        checks[name] = dict(
            diff_bytes=bits(a, b),
            l2=ref.compare(a, t),
            worst=float(per.max()),
            worst_token=float((group_error / grouping_norm.clamp_min(1e-30)).max()),
            worst_row=int(per.argmax()),
        )
    hidden = ref.compare(d.q.float() * d.s.reshape(-1, 1), q.float() * s[:, None])
    prior_q, prior_s = old[1:3]
    trial_q, trial_s = rounding.apply(gate, 1)
    exact_out = projected(d.q, w2, d.s, sw2, ids, False)
    oldlocal = (
        (d.y.float().view(127, 8, 2048) * d.p.float()[:, :, None]).sum(1).bfloat16()
    )
    act = ref.activate(gate)
    gate_v, up_v = gate.float().chunk(2, dim=1)
    peaks = act.abs().argmax(dim=1)
    adj = (prior_s.flatten() != s.flatten()).nonzero().flatten().tolist()
    differences = []
    for row in adj:
        i = int(peaks[row])
        z = gate_v[row, i]
        u = up_v[row, i]
        arr = gate_v.contiguous().view(-1)
        coeffs = [float(rounding.unary(arr, m)[row * 384 + i]) for m in (0, 1, 2, 3)]
        diff = prior_q[row].float() - q[row].float()
        differences.append(
            dict(
                step=row // 8 + 1,
                choice=row % 8,
                expert=int(ids[row]),
                channel=i,
                gate=float(z),
                up=float(u),
                fp32_silu=coeffs,
                saved=[float((v * u).bfloat16()) for v in coeffs],
                torch_act=float(act[row, i]),
                scale_old=float(prior_s[row]),
                scale_reference=float(s[row]),
                scale_trial=float(trial_s[row]),
                mismatch_codes=int((diff != 0).sum()),
                reference_codes=int((trial_q[row] != q[row]).sum()),
            )
        )
    err = (d.q.float() * d.s.reshape(-1, 1) - q.float() * s[:, None]).norm(dim=1)
    wp = err / (q.float() * s[:, None]).norm(dim=1).clamp_min(1e-30)
    packet = {}
    if hasattr(d, "peer"):
        from vllm.distributed import get_tp_group

        group = get_tp_group()
        seq = torch.zeros((127, 2048), dtype=torch.float32, device=d.y.device)
        route = d.y.float().view(127, 8, 2048)
        for r in range(8):
            seq = seq + route[:, r] * d.p[:, r, None]
        parent = ixf.moe_output_reduce_sum(
            input=d.y.view(127, 8, 2048), topk_weight=d.p, scaling_factor=1.0
        )
        from sum_contract import host_sums

        versions = host_sums(d.y, d.p)
        same_local = versions["fused"].to(d.y.device)
        separate = group.all_reduce(seq.bfloat16())
        same = group.all_reduce(same_local)
        old_tp = group.all_reduce(parent)
        target_tp = group.all_reduce(ref_out)
        sameboth = group.all_reduce(d.peer.float())
        delta = (d.peer.float() - target_tp.float()).norm(
            dim=1
        ) / target_tp.float().norm(dim=1).clamp_min(1e-30)
        packet["packet"] = dict(
            local_bytes=bits(d.o, same_local),
            arithmetic="one-round-per-route",
            local_separate_bytes=bits(d.o, seq.bfloat16()),
            tp_separate_bytes=bits(d.peer, separate),
            cpu_separate_bytes=bits(
                seq.bfloat16(), versions["separate"].to(seq.device)
            ),
            same_bytes=bits(d.peer, same),
            rank_diff=bits(sameboth, d.peer.float() * 2),
            vendor_bytes=bits(d.peer, old_tp),
            vendor_l2=ref.compare(d.peer, old_tp),
            ref_l2=ref.compare(d.peer, target_tp),
            worst=float(delta.max()),
        )
    return dict(
        **packet,
        layer=j,
        n=127,
        logits_bytes=bits(d.logits, logits),
        worst_restored=float(wp.max()),
        conditional_down_l2=ref.compare(d.y, exact_out),
        conditional_merged_l2=ref.compare(d.o, oldlocal),
        changed_peaks=differences,
        trial_codes=int((trial_q != q).sum()),
        old_codes=int((prior_q != q).sum()),
        routing=compare_routes(logits, d.p, d.ids, ixf),
        checks=checks,
        restored_l2=hidden,
    )


def finish():
    from ixformer.inference import functions as ixf

    if not checking:
        return
    assert len(prefill) == 192 and not active and len(snapshots) == 127
    for j in range(48):
        data = SimpleNamespace(
            **{k: torch.cat([s[k][j] for s in snapshots]) for k in fields}
        )
        decode.append(verify_decode(j, data, ixf))
        if j % 4 == 3:
            save_rows()
            print("MLP AUDIT DECODE", rank, len(decode), flush=True)
    snapshots.clear()
    cache.clear()
