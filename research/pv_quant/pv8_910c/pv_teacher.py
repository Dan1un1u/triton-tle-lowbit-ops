"""Untimed teacher-forced diagnostic. Logits and token IDs never leave the workers."""

import math
from itertools import combinations, combinations_with_replacement

import torch

STEP = 128
PENDING = []
OBS = {}
LABEL = None
WATCH = False


def begin(rank, mode, iteration):
    global LABEL, WATCH
    assert LABEL is None and not PENDING
    WATCH = rank == 0
    LABEL = (mode, iteration)
    assert LABEL not in OBS


def observe(logits):
    if not WATCH:
        return
    assert LABEL is not None and logits.ndim == 2 and logits.shape[0] == 1
    assert logits.numel() > 100000
    PENDING.append(logits.detach().clone())


def finish(rank):
    global LABEL, WATCH
    if WATCH:
        assert rank == 0 and len(PENDING) == STEP, (rank, len(PENDING))
        # The CPU float32 softmax reduction can lose probability mass over a
        # 150k+ vocabulary. Keep this untimed diagnostic entirely in float64.
        x = torch.cat(PENDING, 0).cpu().double()
        assert x.ndim == 2 and x.shape[0] == STEP and x.amax(-1).isfinite().all()
        p = x.softmax(-1)
        residual = (p.sum(-1) - 1).abs().max().item()
        assert p.isfinite().all() and residual < 1e-10, (LABEL, residual)
        OBS[LABEL] = (p, p.argmax(-1))
    else:
        assert rank != 0 and not PENDING
    length = len(PENDING)
    PENDING.clear()
    WATCH = False
    LABEL = None
    return {"rank": rank, "length": length}


def summarize(rank):
    assert LABEL is None and not PENDING
    if rank:
        assert not OBS
        return {"rank": rank}
    modes = sorted({a for a, _ in OBS})
    steps = sorted({b for _, b in OBS})
    assert len(steps) >= 3
    assert len(OBS) == len(modes) * len(steps)
    shape = next(iter(OBS.values()))[0].shape
    values = {}
    for a, b in combinations_with_replacement(modes, 2):
        # Intra-arm differences use distinct repeats. Across arms compare within
        # each rotated round. The forcing sequence is identical in every sample.
        pairs = list(combinations(steps, 2)) if a == b else [(s, s) for s in steps]
        tv = []
        agree = []
        for first, second in pairs:
            p, i = OBS[a, first]
            q, j = OBS[b, second]
            assert p.shape == q.shape == shape
            tv.append((p - q).abs_().sum(-1).mul_(0.5))
            agree.append(i == j)
        x = torch.stack(tv)
        y = torch.stack(agree).float()
        assert (x >= 0).all() and (x < 1.000001).all()
        values[f"{a}/{b}"] = {
            "pairs": len(pairs),
            "tv": float(x.mean()),
            "p95": float(x.quantile(0.95)),
            "first": float(x[:, 0].mean()),
            "start32": float(x[:, :32].mean()),
            "top1": float(y.mean()),
            "top1_first32": float(y[:, :32].mean()),
            "per_pair_tv": x.mean(1).tolist(),
            "per_position_tv": x.mean(0).tolist(),
        }
        assert math.isfinite(values[f"{a}/{b}"]["tv"])
    OBS.clear()
    return {
        "rank": rank,
        "positions": shape[0],
        "vocab": shape[1],
        "rounds": len(steps),
        "modes": modes,
        "values": values,
    }
