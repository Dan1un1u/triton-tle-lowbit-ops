"""Peak grouping on frozen activations. No oracle timings are production results."""

import json

import torch
from screen import LAYERS, ROOT, summary, tensors


def evaluate(d, idx):
    s, _, v, vs, val, _, _ = tensors(d, idx)
    w = (s - s.amax(-1, keepdim=True)).exp2()
    denom = w.sum(-1, keepdim=True)
    y = w @ val / denom
    t = (w * vs).unflatten(-1, (-1, 128))
    peak = t.amax(-1, keepdim=True).clamp_min(1e-30)
    top = peak.amax(-2, keepdim=True)
    delta = (top / peak).log2()
    out = {}

    def add(name, cap):
        step = cap / 255.0
        rec = ((t / step).round().clamp_max(255) * step).flatten(-2)
        pred = rec @ v / denom
        out[name] = torch.stack(((pred - y).square().sum(-1), y.square().sum(-1)), -1)

    add("page", peak)
    add("row", top)
    for bits in (1, 2, 4):
        for n in (2, 4, 8, 16):
            add(f"row_{bits}_{n}", top * torch.exp2(-bits * (delta / bits).floor().clamp_max(n - 1)))
    # Squeeze out empty buckets. Repeatedly assign largest remaining page and all within factor 2.
    remain = peak
    cap = torch.zeros_like(peak)
    for n in range(1, 17):
        m = remain.amax(-2, keepdim=True)
        if n in (2, 4, 6, 8, 12, 16):
            add(f"greedy_{n}", torch.maximum(cap, m))
        hit = remain >= m * 0.5
        cap = torch.maximum(cap, torch.where(hit, m, 0.0))
        remain = torch.where(hit, 0.0, remain)
    # Unnormalized weights as in the actual fixed-shift kernel.
    raw = (s.exp2() * vs).unflatten(-1, (-1, 128)).amax(-1, keepdim=True).clamp_min(1e-30)
    gap = raw.log2().ceil() - raw.log2()
    add("pow2", peak * gap.exp2())
    add("sqrt2", peak * ((raw.log2() * 2).ceil() * 0.5 - raw.log2()).exp2())
    # Online candidates use a quantization step (not an upper bound) on a power-of-two grid.
    # Map unnormalized exponents back to the stable reference domain without
    # exponentiating the full logit. Includes masked/inactive pages.
    anchor = s.amax(-1, keepdim=True).unsqueeze(-1)
    log_step = (peak / 255.0).log2() + anchor
    grid = peak * (log_step.ceil() - log_step).exp2()
    add("add", grid)
    add("halfbin", torch.where(peak <= grid * 0.75, grid * 0.75, grid))
    return out


if __name__ == "__main__":
    torch.set_num_threads(8)
    for n, trial in [(32768, "sample"), (32768, "heldout"), (24576, "heldout")]:
        groups = {}
        for layer in range(48):
            if (layer in LAYERS) != (trial == "sample"):
                continue
            for rank in range(2):
                d = torch.load(ROOT / f"pv-{n}-{rank}-{layer:02d}.pt", map_location="cpu", weights_only=True)
                for k, x in evaluate(d, slice(0, 9) if trial == "sample" else slice(9, 18)).items():
                    groups.setdefault(k, []).append(x)
        print(
            json.dumps(
                {"context": n, "trial": trial, "metrics": {k: summary(v) for k, v in groups.items()}},
                allow_nan=False,
            ),
            flush=True,
        )
