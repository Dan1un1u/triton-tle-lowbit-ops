"""Worker-local C8 PV dispatch and untimed, same-input shadow audit."""

import json
from hashlib import sha256
from pathlib import Path

import torch
from c8_paged_int8_pv_runtime import PagedInt8PVLink

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "pv_config.json").read_text())
SPEC = CFG["name"]
MODE = "frozen"
CANDIDATE_STATES = False
HITS = []
CHECKS = []
PACKED_LAYERS = []


def select(mode):
    global MODE, CANDIDATE_STATES
    # Only expose the candidate during explicit, untimed document checks.
    # The engine's preflight continues to propagate the frozen C8 output.
    CANDIDATE_STATES = mode == "candidate-shadow"
    if CANDIDATE_STATES:
        assert CFG["candidate_states"] and CFG["all_documents"] and CFG["shadow_guard"]
        assert CFG["outer_eight"] and CFG["route_audit"] and CFG["no_expand"]
        assert not CFG.get("pair_protection")
        mode = "shadow"
    if mode in ("direct", "cached8"):
        assert CFG.get("teacher") and CFG.get("no_expand")
        if mode == "cached8":
            assert CFG.get("prefix_sha256")
    elif mode == "wide":
        assert CFG.get("score_grid") and CFG["no_expand"] and not CFG["wide"]
    elif mode in ("guard4", "keep2"):
        import guard_policy

        assert CFG["guard_grid"] and CFG["outer_eight"] and CFG["no_expand"]
        guard_policy.checked(CFG)
    elif mode == "trial":
        import guard_policy

        assert CFG["vector_trial"] and CFG["outer_eight"] and CFG["no_expand"]
        guard_policy.checked(CFG)
    elif mode in ("inner16", "guard"):
        if mode == "guard":
            import guard_policy

            guard_policy.checked(CFG)
        assert CFG["inner_sha"] and CFG["inner_mid_sha"] and CFG["no_expand"]
    else:
        assert mode in ("frozen", "shadow", "int8", "matched")
    MODE = mode
    CHECKS.clear()
    PACKED_LAYERS.clear()
    HITS.clear()


def status(rank):
    ret = {"rank": rank, "mode": MODE, "hits": list(HITS), "checks": list(CHECKS)}
    if CFG.get("direct_v") or MODE == "direct":
        ret["direct_layers"] = list(PACKED_LAYERS)
    return ret


def eligible(layer, context):
    return context in CFG["contexts"] and layer in CFG["layers"]


def _prepare(shared, state):
    if CFG.get("prefix_sha256"):
        from prefix_v import Center
    else:
        from center_runtime import Center
    values = state.fused_rope.pv_raw.view(32768, 2, 128)
    if not hasattr(shared, "pv_center"):
        raw = state.packed[1]
        scale = state.scales[1]
        center = Center(raw, scale, values)
        if CFG.get("thresholds"):
            import phase_pages

            phase_pages.deploy(CFG, "pv", center)
        shared.pv_center = center
        names = ["pv", "pv16"] if CFG.get("mid_sha") else ["pv"]
        if CFG.get("inner_sha"):
            names.extend(["control", "control16"])
        if CFG.get("paired_phases") or CFG.get("vector_trial"):
            names.extend(["phase", "phase16"])
        if CFG.get("peer_control"):
            names.extend(["peer", "peer16"])
        for name in names:
            if name == "pv16" and CFG["mid_sha"] == CFG["sha"]:
                shared.links[name] = shared.links["pv"]
                continue
            link = PagedInt8PVLink(shared.links[name], center.storage, scale)
            center.bind(
                link,
                wide=(
                    name in ("pv16", "control16", "phase16", "peer16") or CFG["wide"]
                ),
            )
            shared.links[name] = link
    else:
        center = shared.pv_center
        center.raw = state.packed[1]
        center.scale = state.scales[1]
        center.values = values
        if MODE == "cached8":
            # Reuse the same storage, candidate binary and ABI for this ablation.
            from center_runtime import Center as CachedCenter

            CachedCenter.prepare(center)
            CachedCenter.write(center, 0)
        else:
            center.prepare()
            center.write(0)


def _cpu(x):
    return x.detach().cpu().contiguous().clone()


def _capture(state, prepared, output, rank, context, layer):
    # Server-private replays. No model inputs or tensors enter source control.
    path = Path("/result") / f"pv-r{rank}"
    path.mkdir(exist_ok=True, mode=0o700)
    codes = _cpu(prepared[0].codes)
    scales = _cpu(prepared[0].scales)
    assert _cpu(prepared[1]).equal(scales * 8)
    if context == max(CFG["contexts"]):
        torch.save(
            {
                "k": _cpu(state.packed[0][:64]),
                "v": _cpu(state.packed[1][:64]),
                "sk": _cpu(state.scales[0]),
                "sv": _cpu(state.scales[1]),
            },
            path / f"cache-{layer}.pt",
        )
    extra = {}
    if CFG.get("float_qk"):
        q, k = state.fused_rope.pv_ref
        if context == max(CFG["contexts"]):
            torch.save(_cpu(k.view(32768, 2, 128)), path / f"key-{layer}.pt")
        indices = (
            torch.arange(8192) if CFG["all_q"] else torch.arange(192) * 8191 // 191
        )
        sample = (
            q[context - 8192 : context]
            .view(8192, 16, 128)
            .index_select(0, indices.to(q.device))
        )
        extra = {"index": indices, "query": _cpu(sample)}
    torch.save(
        dict(qc=codes, qs=scales, bf=_cpu(output), **extra),
        path / f"rows-{layer}-{context}.pt",
    )


def dispatch(shared, state, context, output, prepared, layer, rank, check):
    def call(mode, buf, observe):
        return shared.attend(
            state.packed,
            state.scales,
            context,
            buf,
            mode,
            prepared=prepared,
            observe=observe,
        )

    if MODE in ("matched", "direct"):
        assert (
            CFG.get("control") == "matched"
            or CFG.get("compare_natural")
            or CFG.get("score_grid")
        )
        assert (CFG["wide"] or CFG.get("score_grid")) and eligible(layer, context)
        assert shared.binary_ids["f16"] == CFG["control_sha"]
        if CFG.get("direct_v") or MODE == "direct":
            from raw_value import pack_raw_bf16

            assert not check and CFG["no_expand"]
            if context == 16384:
                raw = state.fused_rope.pv_raw.view(32768, 2, 128)
                assert raw.dtype == torch.bfloat16 and raw.is_contiguous()
                assert shared.values_bf16.is_contiguous()
                pack_raw_bf16[(2048,)](
                    raw, shared.values_bf16, num_warps=4, multibuffer=False
                )
                PACKED_LAYERS.append(layer)
            assert PACKED_LAYERS[-1] == layer
        result = call("f16", output, check)
        HITS.append((layer, context, shared.binary_ids["f16"]))
        return result, "f16"
    base = "f16" if context == 16384 else "s8"
    custom = "pv16" if context == 16384 or MODE == "wide" else "pv"
    guard = MODE in ("guard", "trial") or (MODE == "shadow" and CFG.get("shadow_guard"))
    if MODE == "trial":
        custom = "phase16" if context == 16384 else "phase"
    if MODE in ("guard4", "keep2"):
        import guard_policy

        kind = guard_policy.grid_arm(MODE, layer)
        if kind == "frozen":
            assert MODE == "keep2" and layer == 2 and eligible(layer, context)
            result = call(base, output, check)
            HITS.append((layer, context, shared.binary_ids[base]))
            return result, base
        if kind == "inner16":
            custom = "control16" if context == 16384 else "control"
    if MODE == "inner16" or (guard and layer in CFG["float_layers"]):
        custom = "control16" if context == 16384 else "control"
    if MODE == "frozen" or not eligible(layer, context):
        result = call(base, output, check)
        if context == 16384 and MODE == "shadow" and CFG.get("capture"):
            _capture(state, prepared, output, rank, context, layer)
        return result, base
    assert not check and prepared is not None
    if context == min(CFG["contexts"]):
        _prepare(shared, state)
        shared.pv_layer = layer
    assert shared.pv_layer == layer
    link = shared.links[custom]
    if MODE == "shadow":
        call(base, output, True)
        flags = shared.reject_flags.cpu().bool()
        if CFG.get("capture"):
            _capture(state, prepared, output, rank, context, layer)
        if CFG.get("raw") and context == 32768:
            target = Path("/result") / f"pv-r{rank}"
            target.mkdir(mode=0o700, exist_ok=True)
            raw = state.fused_rope.pv_raw
            assert raw.shape == (32768, 256) and raw.dtype == torch.bfloat16
            torch.save(_cpu(raw.view(32768, 2, 128)), target / f"value-{layer}.pt")
    before = link.launches
    buf = torch.empty_like(output) if MODE == "shadow" else output
    paired = None
    phase_grid = None
    comparisons = None
    vector = None
    if MODE == "shadow" and CFG.get("no_expand"):
        # The serving path must not depend on a stale BF16 staging buffer.
        # In the untimed audit poison only that buffer. Retain the real V
        # projection, original INT8 cache and reject-only FP16 storage.
        expanded = shared.values_bf16
        if not hasattr(shared, "pv_poison"):
            shared.pv_poison = torch.full_like(expanded, float("nan"))
        try:
            shared.values_bf16 = shared.pv_poison
            if CFG.get("paired_phases") and layer not in CFG["float_layers"]:
                import phase_pair

                comparisons = phase_pair.compare(
                    CFG, shared, call, buf, output, flags, layer, context
                )
            if CFG.get("vector_trial") and (
                layer not in CFG["float_layers"] or CFG.get("peer_control")
            ):
                import vector_pair

                floating = layer in CFG["float_layers"]
                vector = vector_pair.compare(
                    shared, call, buf, context, floating=floating
                )
            if CFG.get("phase_grid"):
                import phase_policy

                phase_grid = phase_policy.compare(
                    shared.pv_center,
                    shared,
                    call,
                    buf,
                    output,
                    flags,
                    custom,
                    layer,
                    context,
                )
                # Only the last (legacy) launch counts towards this call.
                before = link.launches
            if CFG.get("pair_protection") and layer in CFG["float_layers"]:
                from document_proof import paired_mixed

                # Reuse the same prepared Q, K/V pages, scales, fallback and V
                # staging. Save metrics before overwriting this private buffer.
                assert CFG["outer_eight"] and CFG["route_audit"]
                assert custom == ("control16" if context == 16384 else "control")
                other = "pv16" if context == 16384 else "pv"
                launch = shared.links[other].launches
                call(other, buf, True)
                assert shared.links[other].launches == launch + 1
                paired = paired_mixed(
                    output,
                    buf,
                    flags,
                    shared.reject_flags.cpu().bool(),
                    shared.binary_ids[other],
                    layer,
                    context,
                )
            call(custom, buf, True)
        finally:
            shared.values_bf16 = expanded
    else:
        call(custom, buf, MODE == "shadow")
    assert link.launches == before + 1
    HITS.append((layer, context, shared.binary_ids[custom]))
    if MODE in (
        "int8",
        "cached8",
        "inner16",
        "guard",
        "wide",
        "guard4",
        "keep2",
        "trial",
    ):
        return output, custom
    candidate = shared.reject_flags.cpu().bool()
    reject = ~candidate.all(1)
    rows = reject.view(8, 128).T.repeat_interleave(64, 0).repeat_interleave(2, 1)
    if CFG.get("all_documents"):
        from document_proof import measure

        # Only the untimed shadow run. Limit host copies, using independent
        # FP32 CPU checks on layer zero and on all risky tensors.
        assert CFG["shadow_guard"] and not CFG.get("score_grid")
        diverged = not torch.equal(flags, candidate)
        if diverged and CFG.get("route_audit"):
            common = reject & ~flags.all(1)
            rows = (
                common.view(8, 128).T.repeat_interleave(64, 0).repeat_interleave(2, 1)
            )
        d, n, exact, cpu_delta = measure(
            output,
            buf,
            rows,
            layer == 0
            or diverged
            or (paired is not None and layer == 45 and context == 24576),
        )
    else:
        ref = _cpu(output).float()
        pred = _cpu(buf).float()
        assert torch.isfinite(pred).all()
        d = (pred - ref).square().sum(-1)
        n = ref.square().sum(-1)
        exact = pred[rows].equal(ref[rows])
    errors = (d / n.clamp_min(1e-30)).sqrt()
    row = {
        "layer": layer,
        "context": context,
        "rejects": int(reject.sum()),
        "flag_diff": int((candidate != flags).sum()),
        "rejection_exact": exact,
        "l2": float((d.sum() / n.sum()).sqrt()),
        "sq_error": float(d.sum()),
        "sq_norm": float(n.sum()),
        "heads": (d.sum(0) / n.sum(0).clamp_min(1e-30)).sqrt().tolist(),
        "p99": float(errors.quantile(0.99)),
        "max_row": float(errors.max()),
    }
    if vector is not None:
        alternate, trial_flags, sha = vector
        vector_pair.exact(buf, candidate, alternate, trial_flags)
        if floating:
            assert sha == CFG["peer_control"]["peer16" if context == 16384 else "peer"]
            assert custom == ("control16" if context == 16384 else "control")
            row["peer_equal"] = sha
        else:
            assert vector_pair.expected(CFG, "trial", layer, context) == sha
            row["vector_equal"] = sha
    if phase_grid is not None:
        row["phase_grid"] = phase_grid
    if comparisons is not None:
        row["phase_pair"] = comparisons
    if CFG.get("all_documents"):
        row["cpu_l2_delta"] = cpu_delta
        if paired is not None:
            row["mixed_control"] = paired
        if CFG.get("route_audit"):
            from document_proof import routing

            row["routes"] = routing(flags, candidate, d, n)
            if row["flag_diff"]:
                print("PV_ROUTE_DIFF", rank, layer, context, row["routes"], flush=True)
    if CFG.get("score_grid") and context != 16384:
        # Keep the narrow frozen output as the only input to the next layer.
        # Additional same-score comparisons happen only in the untimed shadow.
        assert shared.binary_ids["f16"] == CFG["control_sha"]
        assert shared.binary_ids["pv16"] == CFG["mid_sha"]
        wide_ref, wide_buf = torch.empty_like(output), torch.empty_like(output)
        call("f16", wide_ref, True)
        wide_flags = shared.reject_flags.cpu().bool()
        prior = shared.links["pv16"].launches
        expanded = shared.values_bf16
        try:
            shared.values_bf16 = shared.pv_poison
            call("pv16", wide_buf, True)
        finally:
            shared.values_bf16 = expanded
        assert shared.links["pv16"].launches == prior + 1
        computed = shared.reject_flags.cpu().bool()
        wr, wb = _cpu(wide_ref).float(), _cpu(wide_buf).float()
        assert torch.isfinite(wr).all() and torch.isfinite(wb).all()
        sel = (
            (~computed.all(1))
            .view(8, 128)
            .T.repeat_interleave(64, 0)
            .repeat_interleave(2, 1)
        )
        energy = float(wr.square().sum())
        assert energy > 0
        row["wide_control"] = {
            "sha": [shared.binary_ids["f16"], shared.binary_ids["pv16"]],
            "sq_error": float((wb - wr).square().sum()),
            "sq_norm": energy,
            "l2": float((wb - wr).square().sum() / energy) ** 0.5,
            "rejects": int((~computed.all(1)).sum()),
            "flag_diff": int((wide_flags != computed).sum()),
            "rejection_exact": wb[sel].equal(wr[sel]),
            "score_delta_l2": float((wr - ref).square().sum() / n.sum()) ** 0.5,
            "score_flag_diff": int((wide_flags != flags).sum()),
        }
    if CFG.get("natural") and not CFG.get("all_documents"):
        # Outside timed requests. Compare the host replay against the actual
        # worker's BF16 tensor after all guarded rows have been overwritten.
        def digest(a):
            return sha256(
                a.bfloat16().contiguous().view(torch.int16).numpy().tobytes()
            ).hexdigest()

        row["frozen_output_sha256"] = digest(ref)
        row["candidate_output_sha256"] = digest(pred)
    if CANDIDATE_STATES:
        assert MODE == "shadow" and CFG["all_documents"]
        from document_proof import propagate

        propagate(output, buf, row, shared.binary_ids[custom])
    CHECKS.append(row)
    print(
        "PV_SHADOW",
        rank,
        layer,
        context,
        row["l2"],
        row["rejects"],
        row["flag_diff"],
        flush=True,
    )
    return output, custom if CANDIDATE_STATES else base
