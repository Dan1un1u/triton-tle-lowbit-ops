"""Estimate the proximity of one recorded layer to the C8 safety thresholds.

This is a CPU explanation of the threshold only. The serving decisions and
rejection proofs always come from the device. No corrected output from this
script enters the benchmark or replaces a failed case.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from contract import EXP_GAIN, FRONT_KEYS, score_reference


def log_denominator(x, code, qs, fused):
    tokens, visible = x.shape
    assert visible % 512 == 0
    u = x.reshape(tokens, -1, 512).half()
    first = u[:, 0, :FRONT_KEYS].float().exp().sum(1)
    u[:, 0, :FRONT_KEYS] = -10000
    peak = u.amax(2, keepdim=True).clamp_min(-80.0)
    offset = peak - 5.53125
    shifted = u - offset
    if fused:
        scale = (qs.float() * (1024 / math.sqrt(128))).half().float()
        interior = code.view_as(u)[:, 1:-1]
        shifted[:, 1:-1] = (interior * scale[:, None] - offset[:, 1:-1].float()).half()
    e = shifted.float().exp().half().view(tokens, -1, 4, 128)
    stripes = (e[:, :, 0] + e[:, :, 1]) + (e[:, :, 2] + e[:, :, 3])
    mass = (stripes.float().sum(-1) * 0.5).half().float() * 2.0
    return (first + (mass * peak[:, :, 0].float().exp()).sum(1) / EXP_GAIN).log()


def diagnostic(path, rank, layer, ctx):
    assert rank in (0, 1) and layer in range(48) and ctx in (24576, 32768)
    path = path / ("pv-r" + str(rank))

    def fetch(file):
        return torch.load(path / file, map_location="cpu", weights_only=True)

    data = fetch(f"rows-{layer}-{ctx}.pt")
    cache = fetch(f"cache-{layer}.pt")
    estimates = torch.empty(8192, 16, 3)
    for group in range(2):
        k = (
            cache["k"][: ctx // 512, group]
            .permute(0, 2, 1, 3)
            .reshape(ctx, 128)
            .float()
        )
        for h in range(group * 8, group * 8 + 8):
            for block in range(0, 8192, 512):
                end = ctx - 8192 + block + 512
                sl = slice(block, block + 512)
                dot = data["qc"][sl, h].float() @ k[:end].T
                scale = data["qs"][sl, h, None]
                score = score_reference(dot, scale, False)
                score[:, -512:].masked_fill_(
                    torch.triu(torch.ones(512, 512, dtype=torch.bool), 1), -torch.inf
                )
                code = (dot / 1024).round().clamp(-128, 127)
                estimates[sl, h] = torch.stack(
                    [
                        score.logsumexp(1),
                        log_denominator(score, code, scale, True),
                        log_denominator(score, code, scale, False),
                    ],
                    dim=1,
                )
    assert torch.isfinite(estimates).all()
    tiles = (
        estimates.view(128, 2, 32, 8, 2, 3)
        .permute(3, 0, 1, 2, 4, 5)
        .reshape(1024, 2, 64, 3)
    )
    hi, lo = tiles.amax(2), tiles.amin(2)
    passed = (hi <= 52.0) & (lo >= -40.0)
    distance = torch.minimum((hi - 52).abs(), (lo + 40).abs())
    nearest = distance.amin(-1).flatten().argsort()

    def event(index):
        i, j = divmod(index, 2)
        return {
            "tile": i,
            "half": j,
            "min": lo[i, j].tolist(),
            "max": hi[i, j].tolist(),
            "accepted": passed[i, j].tolist(),
        }

    return {
        "rank": rank,
        "layer": layer,
        "context": ctx,
        "log_thresholds": [-40, 52],
        "columns": ["fp32", "half_affine", "half_shift"],
        "rejected_tiles": (~passed.all(1)).sum(0).tolist(),
        "different": [
            event(i)
            for i in (passed.any(-1) != passed.all(-1))
            .flatten()
            .nonzero()
            .flatten()
            .tolist()
        ],
        "near": [event(i) for i in nearest[:3].tolist()],
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("capture", type=Path)
    cli.add_argument("--rank", type=int, default=1)
    cli.add_argument("--layer", type=int, default=2)
    cli.add_argument("--context", type=int, default=24576)
    args = cli.parse_args()
    with torch.inference_mode():
        print(
            json.dumps(
                diagnostic(args.capture, args.rank, args.layer, args.context),
                allow_nan=False,
            )
        )
