"""Isolate V coding at fixed FP32 probabilities, no rounding of P or PV."""

import json

import torch

from transfer import inputs, raw


def sweep(rank, layer):
    n = 32768
    d, x, scale, _, _, _ = inputs(n, rank, layer)
    poses = torch.tensor(d["positions"], device="cuda").repeat_interleave(8) + n - 8192
    tokens = torch.arange(n, device="cuda")
    first = x[:8192].abs().amax(0).clamp_min(1.0e-12) / 127
    second = raw("cal2", n, rank, layer).abs().amax(0) / 127
    both = torch.maximum(scale, second)
    options = {
        "benchmark": scale,
        "margin1.5": scale * 1.5,
        "margin2": scale * 2,
        "two": both,
        "two_margin": both * 1.25,
        "first": first,
        "two_first": torch.maximum(both, first),
        "first_margin": first * 1.25,
        "first_margin2": first * 2,
        "oracle": x.abs().amax(0).clamp_min(1.0e-12) / 127,
    }
    stats = {}
    for g in range(2):
        q = d["q"][g].cuda().reshape(-1, 128).float()
        k = d["k"][:, g].cuda().reshape(-1, 128).float()
        s = (q @ k.T) * (
            d["qs"][g].cuda().reshape(-1, 1)
            * d["scale"]
            * d["ks"][:, g].cuda().flatten()[None, :]
        )
        p = s.masked_fill(tokens > poses[:, None], -torch.inf).softmax(-1)
        truth = p @ x[:, g]
        for name, sv in options.items():
            code = (x[:, g] / sv[g]).round()
            clipped = code.clamp(-127, 127) * sv[g]
            val = p @ clipped
            stats[name] = stats.get(name, 0) + torch.stack(
                (
                    (val - truth).square().sum(),
                    truth.square().sum(),
                    (code.abs() > 127).float().mean() / 2,
                    (p @ (code * sv[g]) - truth).square().sum(),
                )
            )
    return {k: v.tolist() for k, v in stats.items()}


def run():
    sums = {}
    for layer in range(48):
        if layer == 45:
            continue
        for rank in (0, 1):
            row = sweep(rank, layer)
            for k, v in row.items():
                sums[k] = [a + b for a, b in zip(sums.get(k, [0] * 4), v)]
    print(
        json.dumps(
            {
                k: {
                    "total": 100 * (a / b) ** 0.5,
                    "clip_fraction": 100 * c / 94,
                    "unlimited_code": 100 * (d / b) ** 0.5,
                }
                for k, (a, b, c, d) in sums.items()
            },
            allow_nan=False,
        )
    )
