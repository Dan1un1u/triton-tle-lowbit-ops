"""Independent CPU PyTorch reference for the C8 protected 512-token PV pages."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch


def replay_context(config, capacity):
    """Standalone captures have one length. A panel loops over all stored contexts."""
    ctx = config.get("standalone_context", 16384 if config["mid"] else capacity)
    if ctx is None:
        assert config.get("panel") and not config["vendor"]
        contexts = config["contexts"]
        if config.get("fixed_control"):
            assert not config["mid"] and contexts == [capacity] and not config["wide"]
        else:
            assert contexts == ([16384] if config["mid"] else [24576, capacity])
        ctx = max(contexts)
    assert ctx in (16384, 24576, capacity) and config["mid"] == (ctx == 16384)
    return ctx


def center_reference(v):
    """C8 codes are consumed verbatim, including on protected pages."""
    return torch.zeros_like(v[0], dtype=torch.float32)


def score_reference(dot, qs, mid):
    """Reproduce C8 Fixpipe. Both variants start with the same integer dot."""
    step = 64 if mid else 1024
    score = dot / step
    if not mid:
        score = score.round().clamp(-128, 127)
    return (score.half() * (qs * (step / math.sqrt(128))).half()).float()


def symmetric(x, axis, bf_scale=False):
    s = x.float().abs().amax(axis, keepdim=True) / 127
    if bf_scale:
        s = s.bfloat16().float()
    return (x.float() / s.clamp_min(1e-30)).round().clamp(-127, 127), s


def reference(
    x,
    vc,
    sv,
    positions,
    *,
    unscaled=None,
    first_pages=1,
    recent_pages=1,
    bins=16,
    correction=0.0,
    thresholds="legacy",
):
    """Model a single query head and the signed INT8 matrix product.

    V is the original C8 INT8 code, sv is a channel scale. For FP16 boundary
    pages V/512 is exactly representable. In the inner pages the exact biased
    integer sum is bounded by 512*255*128 < 2**24, so a CPU FP32 bmm is exact.
    The FP16 reduction tree for the denominator need not be bit-exact.
    """
    m = len(x)
    width = len(vc)
    assert x.shape == (m, width) and vc.shape == (width, 128)
    z = x.reshape(m, -1, 512).half()
    last = (width - 8192 + positions) // 512
    page = torch.arange(width // 512)[None, :]
    edge = (page < first_pages) | (page + recent_pages > last[:, None])
    peak = z.amax(-1, True).clamp_min(-80.0)
    shift = peak - 5.53125
    if unscaled is not None:
        interior = (page > 0) & (page < last[:, None])
        scores = torch.where(interior[..., None], unscaled.reshape_as(z), z.float())
        shifted = (scores - shift.float()).half()
    else:
        shifted = z - shift
    e = shifted.float().exp().half()
    multipliers = peak.float().exp()
    # Adding in FP16 at -128 rounds to a grid of 1/16 on the high side.
    # The native floor converts this to the 16 effective phase thresholds.
    lane = torch.arange(512)
    # Independently reconstruct the offsets from absolute key columns.
    # Do not import the worker's table, to catch generation/indexing errors.
    phase = (lane * 5) % 16
    group = (lane % 128) // 16
    if thresholds in ("orbit", "roll"):
        # Derive key addresses independently of the two physical UB copies.
        groups = group[None, :] + page.T * (5 if thresholds == "orbit" else 3)
        phase = (phase[None, :] + 2 * (groups % 8)) % 16
        if thresholds == "orbit":
            phase = (phase + (groups // 8) % 2) % 16
        assert bins == 16 and correction == 0.0
    elif thresholds == "rotate":
        phase = (phase + 2 * group) % 16
    elif thresholds == "xor":
        phase = phase ^ (2 * group)
    elif thresholds == "mirror":
        phase = (phase + 2 * (group // 2)) % 16
        phase = torch.where(group % 2 == 1, 15 - phase, phase)
    elif thresholds != "legacy":
        raise ValueError(thresholds)
    if bins == 8:
        delta = ((phase // 2 + 0.5) / 8.0 - 128.0).half()
    elif bins == 16:
        delta = (phase / 16.0 - 128.0).half()
    elif bins == 1:
        delta = torch.tensor(-127.5, dtype=torch.float16)
    else:
        raise ValueError(bins)
    signed = (e + delta).floor().float().clamp(-128, 127)
    coded = torch.where(edge[..., None], e.float(), signed + 128.0)
    q = e.reshape(m, -1, 4, 128)
    sums = (q[:, :, 0] + q[:, :, 1]) + (q[:, :, 2] + q[:, :, 3])
    mass = (
        (sums.float().sum(-1) * 0.5).half().float() * 2 * multipliers.squeeze(-1)
    ).sum(1, True)
    part = torch.bmm(
        coded.transpose(0, 1).contiguous(), vc.reshape(-1, 512, 128)
    ).transpose(0, 1)
    if correction:
        assert bins == 16
        corr = (
            (phase.float() * 2 - 15) @ vc.reshape(-1, 512, 128) * (correction / 32.0)
        ).round()
        part -= (~edge)[..., None] * corr[None, :, :]
    accum = ((part / 512).half().float() * multipliers).sum(1)
    return (accum * (sv * (512 / 127)) / (mass / 127)).bfloat16().float()


def affine_input(dot, qs, wide):
    """Input to fused row-scale and maximum subtraction on interior pages."""
    step = 64.0 if wide else 1024.0
    val = dot / step
    if not wide:
        val = val.round().clamp(-128, 127)
    return (
        val.half().float()
        * (qs.reshape(-1, 1) * (step / math.sqrt(128))).half().float()
    )


def online_fallback(logits, value):
    """The untruncated score and pair-wise FP16 path of frozen C8."""
    tiles = logits.view(len(logits), -1, 256)
    anchor = tiles.amax(-1).cummax(-1).values
    safe = torch.where(anchor.isfinite(), anchor, 0.0)
    weights = (tiles - safe[..., None]).exp()
    gain = (anchor - safe[:, -1:]).exp()
    mass = (weights.sum(-1) * gain).sum(-1)
    part = torch.bmm(
        weights.half().float().transpose(0, 1).contiguous(), value.reshape(-1, 256, 128)
    ).transpose(0, 1)
    return ((part * gain[..., None]).sum(1) / mass[:, None]).bfloat16().float()


def guarded_reference(
    x,
    dot,
    qs,
    vc,
    sv,
    positions,
    rejected,
    frozen,
    wide,
    *,
    float_inner=False,
    thresholds="legacy",
):
    raw = dot * (qs.reshape(-1, 1) * (128**-0.5))
    raw.masked_fill_(~x.isfinite(), -torch.inf)
    reference_logits = torch.where(frozen[:, None], raw, x)
    pred = torch.empty((len(x), 128))
    fast = ~rejected
    if fast.any():
        pred[fast] = reference(
            x[fast],
            vc,
            sv,
            positions[fast],
            unscaled=affine_input(dot[fast], qs[fast], wide),
            first_pages=len(vc) // 512 if float_inner else 1,
            thresholds=thresholds,
        )
    if rejected.any():
        pred[rejected] = online_fallback(raw[rejected], (vc * sv).bfloat16().float())
    return pred, reference_logits.softmax(-1)


class Errors:
    def __init__(self):
        self.rows = defaultdict(list)

    def evaluate(self, key, value, ref):
        val = value.float()
        d = (val - ref).norm(dim=1)
        n = ref.norm(dim=1)
        assert torch.isfinite(d).all()
        self.rows[key].append(torch.stack([d * d, n * n, d / n.clamp_min(1e-20)]))

    def summary(self):
        out = {}
        for tag, items in self.rows.items():
            d, n, r = torch.cat(items, 1)
            out[tag] = {
                "count": r.numel(),
                "l2": float((d.sum() / n.sum()).sqrt()),
                "p50": float(r.median()),
                "p99": float(r.quantile(0.99)),
                "worst": float(r.max()),
            }
        return out


@torch.inference_mode()
def test(file, args):
    d = torch.load(file, map_location="cpu", mmap=True, weights_only=True)
    qc = d["qc"].float().view(-1, 16, 128)
    qs = d["qs"].float().view(-1, 16, 1)
    names = ["pv8"] + (["inner16"] if "inner16" in d["outputs"] else [])
    rows = (
        torch.arange(8192)
        if args.all
        else torch.cat([torch.arange(t, t + 64) for t in (0, 960, 1024, 4096, 8128)])
    )
    ctx = d["vc"].shape[0]
    wide = d.get("wide", ctx == 16384)
    report = {"rank": d["rank"], "heads": {}, "rows": rows.numel(), "ctx": ctx}
    if d.get("thresholds", "legacy") != "legacy":
        report["thresholds"] = d["thresholds"]
    print("START", file, ctx, d["qc"].shape, d["qs"].shape, flush=True)
    qdiff = 0
    for letter in ("k", "v"):
        raw = d.get(letter)
        if raw is None:
            continue
        quant, scale = symmetric(raw, 0, True)
        assert quant.equal(d[letter + "c"].float()), letter
        assert scale[0].equal(d["s" + letter].float()), letter
    all_stats = Errors()
    for h in range(16):
        g = h // 8
        local = Errors()
        raw = d["v"][:, g].float()
        k = d["kc"][:, g].float().contiguous()
        v = d["vc"][:, g].float().contiguous()
        sv = d["sv"][g].float()
        value = (v * sv).bfloat16().float()
        if "q" in d:
            # Native C8 folds per-channel K scale into Q and multiplies by
            # the FP32 reciprocal of 127. Report NPU/CPU rounding differences.
            rawq = d["q"][rows, h].float()
            folded = rawq * d["sk"][g].float()
            s = folded.abs().amax(-1, keepdim=True) * (1.0 / 127)
            s = torch.where(s > 0, s, 1.0)
            assert s.equal(qs[rows, h])
            q = (folded / s).round().clamp(-127, 127)
            assert (q - qc[rows, h]).abs().max() <= 1
            qdiff += int((q != qc[rows, h]).sum())
            rawk = d["k"][:, g].float().contiguous()
        else:
            raise ValueError("Full BF16 Q is required for the standalone check")
        for pos in range(0, len(rows), args.block):
            ix = rows[pos : pos + args.block]
            rq = q[pos : pos + len(ix)]
            rs = s[pos : pos + len(ix)]
            dot = rq @ k.T
            x = score_reference(dot, rs, wide)
            visible = torch.arange(ctx)[None, :] <= (ctx - 8192 + ix[:, None])
            x.masked_fill_(~visible, -torch.inf)
            p = x.softmax(1)
            fp32 = p @ value
            original = p @ raw
            base = "f16" if wide else "s8"
            s8 = d["outputs"][base][ix, h].float()
            full = (rawq[pos : pos + len(ix)] @ rawk.T) * (128**-0.5)
            full.masked_fill_(~visible, -torch.inf)
            full = full.softmax(1) @ raw

            def track(key, val, target, local=local):
                for dest in (local, all_stats):
                    dest.evaluate(key, val, target)

            track(base + "/float_pv", s8, fp32)
            track(base + "/raw_v", s8, original)
            track(base + "/full_float", s8, full)
            track("qk_only", original, full)
            if wide and ctx == 32768:
                archived = d["outputs"]["s8"][ix, h].float()
                old = (
                    score_reference(dot, rs, False)
                    .masked_fill_(~visible, -torch.inf)
                    .softmax(1)
                )
                track("s8/raw_v", archived, old @ raw)
                track("s8/full_float", archived, full)
                track("s8/qk_only", old @ raw, full)
            for n in names:
                assert d["centers"][n][g].count_nonzero() == 0
                actual = d["outputs"][n][ix, h].float()
                out = reference(
                    x,
                    v,
                    sv,
                    ix,
                    unscaled=affine_input(dot, rs, wide),
                    first_pages=ctx // 512 if n == "inner16" else 1,
                    thresholds=d.get("thresholds", "legacy"),
                )
                for key, target in [
                    ("contract", out),
                    (base, s8),
                    ("float_pv", fp32),
                    ("raw_v", original),
                    ("full_float", full),
                ]:
                    track(n + "/" + key, actual, target)
        report["heads"][str(h)] = local.summary()
        print(
            "HEAD", h, report["heads"][str(h)][names[0] + "/contract"]["l2"], flush=True
        )
    report["qcode_mismatches"] = qdiff
    report["metrics"] = all_stats.summary()
    print("SUMMARY", json.dumps(report["metrics"]), flush=True)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--all", action="store_true")
    cli.add_argument("--block", type=int, default=96)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    records = [test(f, args) for f in sorted(args.folder.glob("proof?.pt"))]
    assert [row["rank"] for row in records] == [0, 1]
    args.out.write_text(json.dumps(records, indent=1, allow_nan=False) + "\n")
    for row in records:
        assert "pv8/contract" in row["metrics"]
        assert all(
            item["l2"] < 0.01
            for key, item in row["metrics"].items()
            if key.endswith("/contract")
        )
