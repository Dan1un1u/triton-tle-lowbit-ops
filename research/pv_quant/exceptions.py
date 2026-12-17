"""Oracle top-page exception screen. No device performance claimed."""

import json

import torch
from screen import LAYERS, ROOT, summary, tensors


def exceptional(d):
    s, _, v, vs, val, _, _ = tensors(d, slice(9, 18))
    w = (s - s.amax(-1, keepdim=True)).exp2()
    denom = w.sum(-1, keepdim=True)
    target = (w @ val) / denom
    block = (w * vs).unflatten(-1, (-1, 128))
    peak = block.amax(-1, keepdim=True)
    ordered = peak.sort(dim=-2, descending=True).values
    result = {}
    for count in (0, 1, 2, 4, 8, 16, 32, 64, 128):
        # Separate max for the largest count pages of each row. All other
        # pages share one scale. Ties use the same value as the shared scale.
        top = ordered[:, :, count : count + 1]
        step = torch.maximum(top, peak).clamp_min(1.0e-30) / 255.0
        approx = ((block / step).round() * step).flatten(-2)
        pred = (approx @ v) / denom
        result[str(count)] = torch.stack(((pred - target).square().sum(-1), target.square().sum(-1)), -1)
    return result


if __name__ == "__main__":
    torch.set_num_threads(8)
    groups = {}
    for layer in range(48):
        if layer in LAYERS:
            continue
        for rank in (0, 1):
            d = torch.load(ROOT / f"pv-32768-{rank}-{layer:02d}.pt", map_location="cpu", weights_only=True)
            for key, pair in exceptional(d).items():
                groups.setdefault(key, []).append(pair)
    print(
        json.dumps(
            {"context": 32768, "trial": "exceptions", "metrics": {k: summary(v) for k, v in groups.items()}}
        )
    )
