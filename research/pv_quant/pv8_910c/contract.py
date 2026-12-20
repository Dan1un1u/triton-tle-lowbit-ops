"""Independent CPU PyTorch reference for the C8 centered probability experiments."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch


def center_reference(v, context=None):
    """Shrink the prefix mean to bound |v-c| by 246 on symmetric C8 codes."""
    n = 8192 if (context or len(v)) == 16384 else 16384
    assert len(v) >= n
    return (v[:n].float().sum(0) * (0.9375 / n)).round()


def split_codes(v, c, *, keep_first=True):
    """Historical V code and positive per-channel step for each 512-key page."""
    z = (v.float() - c).reshape(-1, 512, *v.shape[1:])
    eligible = z.abs()
    if keep_first:
        eligible[0, 0] = 0
    a = torch.where(eligible.amax(1) > 127, 2.0, 1.0)
    main = (z / a[:, None]).round().clamp(-128, 127)
    return main.reshape_as(v).to(torch.int8), a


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


FRONT_KEYS = 2
FINE_PAGES = 6
EXP_GAIN = 252.45929  # exp(5.53125), used before normalization
LO_GAIN = 128


def digits(e):
    """High digit before subtraction of its zero point, signed low digit.

    The device uses FP16 +1024 followed by -1024. All e here are nonnegative
    and below 1024. Adding 1024 thus rounds to the nearest integer, ties even.
    Only the low digit uses floor after adding one half.
    """
    h = e.float().round()
    low = ((e.float() - h) * LO_GAIN + 0.5).floor().clamp(-128, 127)
    return h.clamp(0, 255), low


def reference(x, vc, sv, c, offset=None, *, keep_first=True, fine_pages=None):
    """Device-independent PyTorch oracle, one query head at a time.

    x contains the masked C8 scores. vc is the unmodified signed V cache,
    sv is the static per-channel BF16 scale and c is in INT8 code units.
    The kernel has fixed parameters. The kwargs enable offline ablations.
    """
    m = x.shape[0]
    assert vc.shape == (x.shape[1], 128)
    last = torch.isfinite(x).sum(1) - 1 if offset is None else len(vc) - 8192 + offset
    active = last // 512
    # CPU calls see a page-aligned prefix of the original cache.
    # The first page of the 24K chunk ends at 16896.
    depth = 3 if len(vc) <= 16384 else FINE_PAGES
    fine_pages = depth if fine_pages is None else fine_pages
    assert int(active.min()) >= depth and 0 <= fine_pages <= depth
    u = x.reshape(m, -1, 512).to(dtype=torch.float16, copy=True)
    anchor = u[:, 0, :FRONT_KEYS].float().exp() * EXP_GAIN
    if keep_first:
        u[:, 0, :FRONT_KEYS] = -10000
    else:
        anchor.zero_()
    peak = u.amax(-1, True).clamp_min(-80)
    e = (u - (peak - 5.53125)).float().exp().half()
    q = (e - 127.5).floor().clamp(-128, 127).float() + 128
    mult = peak.float().exp()
    # Halve four stripes before FP16 reduction so even the densest page fits.
    z = e.view(m, -1, 4, 128)
    z = (z[:, :, 0] + z[:, :, 1]) + (z[:, :, 2] + z[:, :, 3])
    norm = (z.float().sum(-1) / 2).half().float() * 2 * mult.squeeze(-1)

    # Include the zero-point correction in q, algebraically equivalent to the
    # initial Cube bias. 512*255*128 < 2**24, so these sums are exact in FP32.
    code, step = split_codes(vc, c, keep_first=keep_first)
    main = torch.bmm(q.transpose(0, 1).contiguous(), code.float().view(-1, 512, 128))
    part = (main.transpose(0, 1) * step[None] / 512).half().float()
    historical = torch.arange(e.shape[1])[None, :] <= active[:, None] - depth
    for j in active.unique().tolist():
        who = active == j
        for pg in range(j - depth + 1, j + 1):
            v_page = vc[pg * 512 : pg * 512 + 512].float()
            if pg <= j - fine_pages:
                # Only used by ablate.py. Preserve the causal cache contract
                # when testing a single probability byte on a terminal page.
                part[who, pg] = (q[who, pg] @ v_page / 512).half().float()
                continue
            high, low = digits(e[who, pg])
            y0 = (high @ v_page / 512).half().float()
            y1 = (low @ v_page / (512 * LO_GAIN)).half().float()
            part[who, pg] = y0 + y1
    raw = (vc[:FRONT_KEYS] * sv).bfloat16().float()
    acc = (part * mult).sum(1) + anchor @ (raw / sv - c) / 512
    mass = norm.sum(1, True) + anchor.sum(1, True)
    centered_mass = (norm * historical).sum(1, True) + anchor.sum(1, True)
    out = (acc * sv * 512 + c * sv * centered_mass) / mass
    return out.bfloat16().float()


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
    center,
    positions,
    rejected,
    frozen,
):
    """Return same-contract output and ideal probabilities for the C8 routing.

    Recompute online fallback from the original INT32 dot on rejected rows.
    The saved device flags select branches, not the values of the oracle.
    """
    reference_logits = x
    if not (rejected.any() or frozen.any()):
        return reference(x, vc, sv, center, positions), x.softmax(-1)
    wide = dot * (qs.reshape(-1, 1) * (128**-0.5))
    wide.masked_fill_(~x.isfinite(), -torch.inf)
    reference_logits = torch.where(frozen[:, None], wide, x)
    pred = torch.empty((len(x), 128), dtype=torch.float32)
    fast = ~rejected
    if fast.any():
        pred[fast] = reference(x[fast], vc, sv, center, positions[fast])
    if rejected.any():
        pred[rejected] = online_fallback(wide[rejected], (vc * sv).bfloat16().float())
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
    names = ["pv8"]
    rows = (
        torch.arange(8192)
        if args.all
        else torch.cat([torch.arange(t, t + 64) for t in (0, 960, 1024, 4096, 8128)])
    )
    ctx = d["vc"].shape[0]
    wide = d.get("wide", ctx == 16384)
    report = {"rank": d["rank"], "heads": {}, "rows": rows.numel(), "ctx": ctx}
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
            for n in names:
                ref = d["centers"][n][g].float()
                want = center_reference(v)
                assert want.equal(ref)
                actual = d["outputs"][n][ix, h].float()
                out = reference(x, v, sv, want, ix)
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
        base = "f16" if row["ctx"] == 16384 else "s8"
        assert row["metrics"]["pv8/contract"]["l2"] < 0.01
        assert row["metrics"]["pv8/" + base]["l2"] < 0.01
