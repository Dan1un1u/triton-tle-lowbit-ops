"""Independent full coverage of routed Prefill, including all 384-channel boundaries.

Both partitions are reconstructed from the original input and checkpoint scales.
The model does not see this output. Untimed; cache only one extra weight partition
at a time to leave room for the independent reference on a 32-GiB die.
"""

import torch
import mlp_reference as ref
import mlp_panel as audit
import seq_shard
import tp_reference

SWEEP = None
pending_sweep = []


def frozen(args, weights):
    from ixformer.inference import functions as ixf
    from qwen3_int8 import t150_moe as tm
    from qwen3_int8.int8_gemm import expert_row_tiles
    from portable.swiglu import swiglu_int8

    layer, codes, scales, ids, sort, dtype = args
    _, ix, sizes, _ = sort(ids, 128)
    ix = ix.flatten().contiguous()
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
    down = tm.blocked_expert_gemm(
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
    return ixf.moe_output_reduce_sum(
        input=down.view(8192, 8, 2048), topk_weight=weights, scaling_factor=1.0
    )


def ordered(x, w):
    rows = x.view(4096, 8, 2048)
    total = torch.zeros((4096, 2048), device=x.device, dtype=torch.float32)
    for i in range(8):
        total = torch.addcmul(total, rows[:, i, :].float(), w[:, i, None])
    return total.bfloat16()


def reference(codes, scales, ids, w, out, left, right, late=False, staging=None):
    ec, es, v, q, s, y, routes = out
    local = ids.flatten().long()
    ix = local.argsort(stable=True)
    assert torch.equal(ix, routes.long())
    counts = torch.bincount(local, minlength=128).tolist()
    wrong_x = audit.bits(ec, codes[ix // 8])
    wrong_s = audit.bits(es.flatten(), scales.flatten()[ix // 8])
    assert wrong_x == wrong_s == 0
    records = {}
    experts = []
    target = torch.empty_like(y)
    target_w = actual_w = w
    if staging is not None:
        import seq_guard_reference as gr

        assert late and SWEEP is None
        mode, floor = staging
        target_w = w.clone()
        actual_w = w.clone()
        if mode >= 6:
            _, gain = gr.shifts(*s.reshape(2, -1).unbind(), floor)
            actual_w.view(-1)[ix] = w.reshape(-1)[ix] * gain
    if SWEEP is not None:
        assert late and not pending_sweep
        pending_sweep.append(SWEEP(y, w))

    def report(k, t, r):
        records.setdefault(k, []).append(ref.stats(t, r))

    current = 0
    for e, n in enumerate(counts):
        if n == 0:
            continue
        experts.append(e)
        idx = ix[current : current + n]
        token = idx // 8
        x = codes[token]
        xs = scales[token]
        parts = []
        part_scales = []
        for j, (w13, s13, w2, s2) in enumerate((left, right)):
            row = slice(current + j * 32768, current + j * 32768 + n)
            aux = ref.project(x, w13[e], xs, s13[e])
            act = ref.activate(aux)
            z, a = ref.quant(act)
            part_scales.append(a)
            report("activation" + str(j), v[row], act)
            report("codes" + str(j), q[row], z)
            report("scale" + str(j), s[row], a)
            report(
                "swiglu" + str(j), q[row].float() * s[row, None], z.float() * a[:, None]
            )
            if late:
                parts.append(ref.exact_dot(z, w2[e]).float() * a[:, None])
            else:
                parts.append(ref.project(z, w2[e], a, s2[e]))
        merged = parts[0].float() + parts[1].float()
        if late:
            assert torch.equal(left[3][e], right[3][e])
            merged = merged * left[3][e].float().view(1, -1)
        if SWEEP is not None:
            pending_sweep[-1].insert(idx, parts, merged, left[3][e].float().view(1, -1))
        if staging is not None:
            merged, gain = gr.merge(
                parts, part_scales, left[3][e].float().view(1, -1), mode, floor
            )
            target_w.view(-1)[idx] = w.reshape(-1)[idx] * gain
        else:
            merged = merged.bfloat16()
        report("down", y[idx], merged)
        target[idx] = merged
        current += n
    assert current == 32768
    acc = ordered(target, target_w)
    got = ordered(y, actual_w)
    stats = dict(
        relative_l2={},
        mismatch={},
        worst_expert={},
        pass_all=True,
        rows=65536,
        logical_routes=32768,
        experts=len(experts),
        diff_bytes={},
        sequence=True,
    )
    for name, values in records.items():
        a = torch.stack(values).cpu().double()
        d = [ref.l2(u) for u in a.tolist()]
        stats["relative_l2"][name] = ref.l2(a.sum(0).tolist())
        stats["mismatch"][name] = int(a[:, 2].sum())
        stats["worst_expert"][name] = dict(
            expert=experts[d.index(max(d))], relative_l2=max(d)
        )
        stats["pass_all"] &= max(d) < 0.01
    return acc, got, stats


def pre(args, outputs, weights, seq, left, right, late=False, staging=None):
    from ixformer.inference import functions as ixf

    layer, codes, scales, ids, route, dtype = args
    rank = audit.rank
    assert (
        len(audit.active) == 1 and len(audit.prefill) == seq and not audit.local_target
    )
    logits = audit.active.pop()
    assert logits.shape == (8192, 128)
    take = slice(rank * 4096, rank * 4096 + 4096)
    if ids.shape == (4096, 8):
        routing = audit.compare_routes(logits[take], weights, ids, ixf)
        assert routing["frozen_ids"] == routing["frozen_weight_bytes"] == 0
        weights, ids = ixf.moe_topk_softmax(logits.float(), 8, renormalize=False)
        weights = weights / weights.sum(-1, keepdim=True)
        args = layer, codes, scales, ids, route, dtype
        routing.update(local_tokens=4096, full_projection_diff_bytes=0)
    else:
        routing = audit.compare_routes(logits, weights, ids, ixf)
    old = frozen(args, weights)
    tf = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        expected, candidate, stats = reference(
            codes[take],
            scales[take],
            ids[take],
            weights[take],
            outputs,
            left,
            right,
            late,
            staging,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf
    audit.local_target.extend([old, expected, candidate])
    audit.prefill.append(
        dict(chunk=seq // 48, layer=seq % 48, routing=routing, **stats)
    )
    if seq % 8 == 7 or seq == 0:
        audit.save_rows()
        print("MLP AUDIT SEQUENCE", rank, seq, stats["pass_all"], flush=True)


def endpoint(actual, group, pack=True):
    assert len(audit.local_target) == 3 and audit.checking
    old, target, computed = audit.local_target

    def err(t):
        delta = (actual.float() - t.float()).norm(dim=1) / t.float().norm(
            dim=1
        ).clamp_min(1e-30)
        return dict(
            l2=ref.compare(actual, t),
            worst=float(delta.max()),
            row=int(delta.argmax()),
            changed=int((actual != t).sum()),
        )

    def collect(x, quant=pack):
        z = tp_reference.float_reference(x, 2, 32).bfloat16() if quant else x
        return seq_shard.gather(z, group.device_group)

    summed = group.all_reduce(actual.float())
    baseline = group.all_reduce(old)
    if SWEEP is not None:
        begin = audit.rank * 4096
        own = slice(begin, begin + 4096)
        audit.prefill[-1]["round_sweep"] = pending_sweep.pop().report(
            baseline[own], actual[own], computed, ordered
        )
    stats = dict(
        tp_nonidentical=int((actual.float() * 2 != summed).sum()),
        frozen=err(baseline),
        uncompressed_candidate=err(collect(computed, False)),
        torch_local=err(collect(computed)),
        torch_chain=err(collect(target)),
        clipped=[],
    )
    audit.prefill[-1]["tp"] = stats
    audit.local_target.clear()
