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
HITS = []
CHECKS = []


def select(mode):
    global MODE
    assert mode in ("frozen", "shadow", "int8")
    MODE = mode
    CHECKS.clear()
    HITS.clear()


def status(rank):
    ret = {"rank": rank, "mode": MODE, "hits": list(HITS), "checks": list(CHECKS)}
    return ret


def eligible(layer, context):
    return context in CFG["contexts"] and layer in CFG["layers"]


def _prepare(shared, state, context):
    from center_runtime import Center

    if not hasattr(shared, "pv_center"):
        raw = state.packed[1]
        scale = state.scales[1]
        center = Center(raw, scale, context)
        shared.pv_center = center
        for name in ["pv", "pv16"] if CFG.get("mid_sha") else ["pv"]:
            if name == "pv16" and CFG["mid_sha"] == CFG["sha"]:
                shared.links[name] = shared.links["pv"]
                continue
            link = PagedInt8PVLink(shared.links[name], center.storage, scale)
            center.bind(link, wide=(name == "pv16" or CFG["wide"]))
            shared.links[name] = link
    else:
        center = shared.pv_center
        center.raw = state.packed[1]
        center.scale = state.scales[1]
        center.prepare(context)
        center.write(0, 16384 if context == 16384 else 32768)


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

    base = "f16" if context == 16384 else "s8"
    custom = "pv16" if context == 16384 else "pv"
    if MODE == "frozen" or not eligible(layer, context):
        result = call(base, output, check)
        if context == 16384 and MODE == "shadow" and CFG.get("capture"):
            _capture(state, prepared, output, rank, context, layer)
        return result, base
    assert not check and prepared is not None
    if context in (16384, 24576):
        _prepare(shared, state, context)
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
    if MODE == "shadow" and CFG.get("no_expand"):
        # The serving path must not depend on a stale BF16 staging buffer.
        # In the untimed audit poison only that buffer. Keep the C8 INT8 cache and
        # reject-only FP16 storage unchanged.
        expanded = shared.values_bf16
        if not hasattr(shared, "pv_poison"):
            shared.pv_poison = torch.full_like(expanded, float("nan"))
        try:
            shared.values_bf16 = shared.pv_poison
            call(custom, buf, True)
        finally:
            shared.values_bf16 = expanded
    else:
        call(custom, buf, MODE == "shadow")
    assert link.launches == before + 1
    HITS.append((layer, context, shared.binary_ids[custom]))
    if MODE == "int8":
        return output, custom
    candidate = shared.reject_flags.cpu().bool()
    reject = ~candidate.all(1)
    rows = reject.view(8, 128).T.repeat_interleave(64, 0).repeat_interleave(2, 1)
    if CFG.get("benchmark"):
        # Audit all elements, reduce the 128-channel axis in FP32 on NPU.
        # This avoids exporting two full activation tensors for every item.
        base32 = output.reshape(8192, 16, 128).float()
        new32 = buf.reshape(8192, 16, 128).float()
        d, n = torch.stack(
            ((new32 - base32).square().sum(-1), base32.square().sum(-1))
        ).cpu()
        assert torch.isfinite(d).all() and torch.isfinite(n).all() and n.sum() > 0
        rejection_exact = not reject.any() or _cpu(buf)[rows].equal(_cpu(output)[rows])
    else:
        ref = _cpu(output).float()
        pred = _cpu(buf).float()
        assert torch.isfinite(pred).all()
        d = (pred - ref).square().sum(-1)
        n = ref.square().sum(-1)
        rejection_exact = pred[rows].equal(ref[rows])
    errors = (d / n.clamp_min(1e-30)).sqrt()
    if CFG.get("benchmark"):
        e = errors.view(-1)
        i = (e.numel() - 1) * 99
        lo, rem = divmod(i, 100)
        p99 = (
            e.kthvalue(lo + 1).values * (100 - rem) + e.kthvalue(lo + 2).values * rem
        ) / 100
    else:
        p99 = errors.quantile(0.99)
    row = {
        "layer": layer,
        "context": context,
        "rejects": int(reject.sum()),
        "flag_diff": int((candidate != flags).sum()),
        "rejection_exact": bool(rejection_exact),
        "l2": float((d.sum() / n.sum()).sqrt()),
        "sq_error": float(d.sum()),
        "sq_norm": float(n.sum()),
        "heads": (d.sum(0) / n.sum(0).clamp_min(1e-30)).sqrt().tolist(),
        "p99": float(p99),
        "max_row": float(errors.max()),
    }
    if CFG.get("natural") and not CFG.get("benchmark"):
        # Outside timed requests. Compare the host replay against the actual
        # worker's BF16 tensor after all guarded rows have been overwritten.
        def digest(a):
            return sha256(
                a.bfloat16().contiguous().view(torch.int16).numpy().tobytes()
            ).hexdigest()

        row["frozen_output_sha256"] = digest(ref)
        row["candidate_output_sha256"] = digest(pred)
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
    return output, base
