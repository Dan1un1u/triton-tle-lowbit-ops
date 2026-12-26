"""Sufficient (per-wave) range test for using the rounded exponent shortcut."""

import json
import math
from pathlib import Path

import torch
from fixtures import encode, request


def norm_view(x):
    c, s = encode(x)
    return torch.linalg.vector_norm(c.float(), dim=-1) * s, s


def bounds(layer, n):
    q, k, v = request(layer, n, torch.bfloat16)
    qn, qs = norm_view(q)
    kn, ks = norm_view(k)
    alpha = math.log2(math.e) / math.sqrt(128)
    qn = qn.reshape(-1, 4, 4, 8).transpose(1, 2).reshape(-1, 4, 32).amax(-1)
    qs = qs.reshape(-1, 4, 4, 8).transpose(1, 2).reshape(-1, 4, 32).amax(-1)
    peak = kn[256 : n - 256].amax(0)
    score = qn * peak * alpha
    crude = qs * ks[256 : n - 256].amax(0) * alpha * 128 * 127 * 127
    tiles = kn[256 : n - 256].view(-1, 128, 4).amax(dim=1)
    blocks = qn[:, None, :] * tiles[None, :, :] * alpha
    # The wave bound covers 16x2 query rows. Even when a page is causal
    # masked, conservatively include it for the safety decision.
    return dict(
        layer=layer,
        keys=n,
        peak=float(score.max()),
        max_q=float(qn.max()),
        max_k=float(peak.max()),
        crude_beyond=int((crude > 104).sum()),
        waves=score.numel(),
        pairs=blocks.numel(),
        blocks_over=int((blocks > 104).sum()),
        over={int(x): int((score > x).sum()) for x in (88, 96, 104, 106, 109, 119)},
    )


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    rows = []
    for n in (16384, 24576, 32768):
        for layer in range(48):
            rows.append(bounds(layer, n))
            if layer % 4 == 3:
                Path("bounds.json").write_text(json.dumps(rows, indent=2) + "\n")
                print(n, layer, rows[-1]["peak"], rows[-1]["over"][104], flush=True)


if __name__ == "__main__":
    main()
