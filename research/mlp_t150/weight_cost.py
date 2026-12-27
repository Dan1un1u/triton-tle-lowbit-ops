"""Measure the lossless width budget of existing INT8 expert weights.

No checkpoint changes. Only aggregates by projection leave this diagnostic.
"""

import json
import math
from pathlib import Path
import torch
import micro as m


def measure(x):
    assert x.dtype == torch.int8 and x.is_contiguous()
    # Integer counts per expert avoid lossy histogram arithmetic.
    import numpy as np

    # Do not cast integer histograms to device FP64. Keep immutable
    # counts on the host until conversion, compare both implementations.
    cpu = x.cpu()
    hist = torch.from_numpy(
        sum(
            (
                np.bincount(e.reshape(-1).view(np.uint8), minlength=256)
                for e in cpu.numpy()
            )
        )
    ).roll(128)
    dev = torch.stack(
        [torch.bincount((e.int() + 128).flatten(), minlength=256) for e in x]
    ).sum(0)
    assert hist.sum().item() == x.numel() and hist.count_nonzero().item() > 128
    h = hist.double() / x.numel()
    assert 0.99999 < float(h.sum()) < 1.00001
    entropy = -(h[h > 0] * torch.log2(h[h > 0])).sum()
    rtn = dict(
        entropy_bits=float(entropy),
        histogram_match=bool(torch.equal(dev.cpu(), hist)),
        cast_match=bool(torch.equal(dev.double().cpu(), hist.double())),
        code_count=x.numel(),
        channels=x.size(0) * x.size(1),
        tails={},
        dense_peak={},
    )
    for g in (8, 16, 32, 64, 128, x.shape[-1]):
        if x.shape[-1] % g:
            continue
        blocks = x.view(-1, g)
        hi, lo = blocks.amax(1), blocks.amin(1)
        widths = {}
        for b in (5, 6, 7):
            peak = 1 << (b - 1)
            outliers = (lo < -peak) | (hi >= peak)
            fraction = float(outliers.float().mean())
            widths[str(b)] = dict(
                exception_groups=fraction, bits_if_bitmap=b + (8 - b) * fraction + 1 / g
            )
        rtn["dense_peak"][g] = widths
    for b in (5, 6, 7):
        peak = 1 << (b - 1)
        # Index and full code as a practical upper estimate, Entropy as a lower bound.
        p = float(1 - h[128 - peak : 128 + peak].sum())
        assert abs(p - float(((x < -peak) | (x >= peak)).float().mean())) < 2e-6
        hb = -sum(prob * math.log2(prob) for prob in (p, 1 - p) if prob > 0)
        rtn["tails"][b] = dict(
            tail_fraction=p,
            indexed_bits=b + p * (8 + math.ceil(math.log2(x.shape[-1]))),
            b_plus_position_mask_entropy=b + hb + p * (8 - b),
        )
    return rtn


def main():
    args = m.arguments().parse_args()
    out = []
    for k in args.chunks.split(","):
        c = m.load(args.rank, int(k))
        r = dict(rank=c.rank, layer=c.layer, chunk=int(k))
        for n in ["w13_weight", "w2_weight"]:
            z = r[n] = measure(getattr(c, n))
            print(
                args.rank,
                c.layer,
                n,
                z["entropy_bits"],
                z["tails"][7],
                z["dense_peak"][8]["7"],
                flush=True,
            )
        out.append(r)
        Path("/reports/rows.json").write_text(json.dumps(out))
        del c


if __name__ == "__main__":
    main()
