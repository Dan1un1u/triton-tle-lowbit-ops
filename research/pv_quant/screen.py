"""P-only error vs same Q/K/V, plus isolated K and V re-encoding errors."""

import json
import math
from pathlib import Path

import torch

ROOT = Path("/fixtures")
LAYERS = (0, 8, 16, 24, 32, 40, 47)


def tensors(data, indices):
    n = data["context"]
    q = data["q"][:, indices].reshape(2, -1, 128).float()
    qs = data["qs"][:, indices].reshape(2, -1, 1)
    k = data["k"].permute(1, 0, 2, 3).reshape(2, n, 128).float()
    v = data["v"].permute(1, 0, 3, 2).reshape(2, n, 128).float()
    ks = data["ks"].permute(1, 0, 2).reshape(2, 1, n)
    vs = data["vs"].permute(1, 0, 2).reshape(2, 1, n)
    end = (torch.tensor(data["positions"])[indices] + n - 8192).repeat_interleave(8)
    visible = torch.arange(n)[None, :] <= end[:, None]
    assert (ks >= 0).all() and (vs > 0).all()

    def scores(keys, scales):
        raw = q @ keys.transpose(1, 2)
        factor = qs * (data["scale"] * math.log2(math.e)) * scales
        return (raw * factor).masked_fill(~visible[None], -torch.inf)

    score = scores(k, ks)
    kps = ks.unflatten(-1, (-1, 128)).amax(-1, keepdim=True).expand(-1, -1, -1, 128).flatten(-2)
    oldscore = scores((k * ks.mT / kps.mT).round().clamp(-127, 127), kps)
    val = v * vs.mT
    vhs = vs.amax(-1, keepdim=True)
    oldval = (val / vhs).round().clamp(-127, 127) * vhs
    return score, oldscore, v, vs, val, oldval, end


def normal(x):
    return x / x.sum(-1, keepdim=True).clamp_min(1.0e-30)


def units(x, group, levels=127):
    peak = x.unflatten(-1, (-1, group)).amax(-1, keepdim=True)
    step = peak.clamp_min(1.0e-30) / levels
    return ((x.unflatten(-1, (-1, group)) / step).round() * step).flatten(-2)


def old_prob(s, end):
    probes = torch.stack((torch.zeros_like(end), end // 128 // 2, end // 128), dim=-1)
    sampled = s.unflatten(-1, (-1, 128)).amax(-1).gather(-1, probes[None].expand(2, -1, -1))
    shift = (sampled.amax(-1, keepdim=True) + 1).ceil()
    return normal(((s - shift).clamp_max(0).exp2() * 127).round())


def evaluate(d, idx):
    s, old, v, vs, val, ov, end = tensors(d, idx)
    w = (s - s.amax(-1, keepdim=True)).exp2()
    p = normal(w)
    op = normal((old - old.amax(-1, keepdim=True)).exp2())
    ref = p @ val
    cases = {}

    def add(name, result, target=ref):
        cases[name] = torch.stack([(result - target).square().sum(-1), target.square().sum(-1)], -1)

    actual = d["observed"][idx].view(-1, 2, 8, 128).permute(1, 0, 2, 3).reshape(2, -1, 128).float()
    add("frozen", actual)
    add("old_k", op @ val)
    add("old_v", p @ ov)
    add("old_kv", op @ ov)
    oldout = old_prob(old, end) @ ov
    add("old_p_only", oldout, op @ ov)
    add("old_total", oldout)
    add("probe_p_only", old_prob(s, end) @ val)
    for g in (128, 256, 512, 1024, s.size(-1)):
        name = "row" if g == s.size(-1) else str(g)
        q = units(w, g)
        add("p" + name, normal(q) @ val)
        add("old_p" + name, normal(units((old - old.amax(-1, keepdim=True)).exp2(), g)) @ ov, op @ ov)
        # Fold per-token V scale into the exponent weight. No V re-encoding.
        for levels in (127, 255):
            codes = units(w * vs, g, levels)
            add("fold" + name + "_" + str(levels), (codes @ v) / w.sum(-1, keepdim=True))
            if levels == 127:
                add("decode" + name, (codes @ v) / (codes / vs).sum(-1, keepdim=True))
    page = torch.arange(s.size(-1)) // 128
    for keep in (1, 4, 16):
        mask = (page[None, :] < keep) | (page[None, :] > (end // 128 - keep)[:, None])
        middle = w.masked_fill(mask[None], 0)
        approx = units(middle, s.size(-1))
        add("edges" + str(keep), normal(torch.where(mask[None], w, approx)) @ val)
    return cases


def summary(vals):
    x = torch.cat(vals).reshape(-1, 2).double()
    rel = (x[:, 0] / x[:, 1].clamp_min(1.0e-30)).sqrt()
    return {
        "rows": len(x),
        "l2": (x[:, 0].sum() / x[:, 1].sum()).sqrt().item(),
        "p99": rel.quantile(0.99).item(),
        "worst": rel.max().item(),
    }


if __name__ == "__main__":
    torch.set_num_threads(8)
    for n, trial in [(32768, "sample"), (32768, "heldout"), (24576, "heldout")]:
        layers = LAYERS if trial == "sample" else [x for x in range(48) if x not in LAYERS]
        idx = slice(0, 9) if trial == "sample" else slice(9, 18)
        groups = {}
        for layer in layers:
            for r in range(2):
                d = torch.load(ROOT / f"pv-{n}-{r}-{layer:02d}.pt", map_location="cpu", weights_only=True)
                assert d["layer"] == layer and d["rank"] == r and d["context"] == n
                for name, val in evaluate(d, idx).items():
                    groups.setdefault(name, []).append(val)
        out = {name: summary(vals) for name, vals in groups.items()}
        print(json.dumps({"context": n, "trial": trial, "metrics": out}), flush=True)
