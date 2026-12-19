"""Check tile recovery in the same captured graph, including stale-output guards."""

import json
import sys

import torch
from head import Replay
from online import FROZEN_HASH, base, make
from pv_policy import PLANS, resolve


@torch.inference_mode()
def check(arm, context, rank, layer):
    tier = resolve(arm, layer, context)
    if tier not in PLANS:
        raise ValueError("Choose a layer with the mass guard")
    o = Replay(context, rank, layer)
    graphs, _, out, flags, _ = make(o, arm)
    graphs["total"].replay()
    assert not flags.any() and torch.isfinite(out).all()
    # A clean all-zero Q gives uniform attention. Only the selected query
    # row in each of two distinct CTAs will later cross the FP32 exp2 range.
    q = o.q.reshape(2, 8192, 8, 128)
    q.zero_()
    o.qs.fill_(4)
    o.raw[0].fill_(1)
    o.raw[2].fill_(4)
    graphs["total"].replay()
    clean = out.clone()
    assert not flags.any() and torch.isfinite(clean).all()
    pos = [(0, 121, 1, 1), (1, 7502, 7, -1)]
    mask = torch.zeros((8192, 16), device=out.device, dtype=torch.bool)
    ids = []
    for group, t, h, sign in pos:
        q[group, t, h].fill_(sign)
        lo = t // 64 * 64
        ids.append(2 * (127 - t // 64) + group)
        mask[lo : lo + 64, group * 8 : group * 8 + 8] = True
    # Signs give respectively +181 and -181 in the natural-log domain.
    # Poison the output so a skipped write cannot pass this test.
    out.fill_(float("nan"))
    graphs["total"].replay()
    assert torch.isfinite(out).all()
    assert 128 < float(o.gate[2]) < 1024
    marked = flags.nonzero().flatten().tolist()
    assert marked == sorted(ids), (marked, ids)
    expected = torch.full_like(out, float("nan"))
    o.bf(512, False, base, expected, torch.ones_like(flags), 2)
    assert torch.isfinite(expected).all()
    assert torch.equal(out[mask], expected[mask])
    assert torch.equal(out[~mask], clean[~mask])
    # All rows in this control have identical weights even at extreme logits.
    # Check the masked output against an independent uniform prefix average.
    v = o.raw[1].transpose(-1, -2).float()
    sv = o.raw[3].transpose(1, 2)
    vd = (v * sv[..., None]).transpose(0, 1).reshape(2, context, 128)
    worst = 0.0
    for g, t, h, _ in pos:
        target = vd[g, : context - 8192 + t + 1].mean(dim=0)
        y = out[t, g * 8 + h].float()
        rel = float((y - target).norm() / target.norm().clamp_min(1.0e-12))
        worst = max(worst, rel)
    assert worst < 0.01, worst
    q.zero_()
    graphs["total"].replay()
    assert not flags.any() and torch.equal(clean, out)
    # A missing page is a global guard. The original masked running-max
    # implementation must handle it and the next clean call must recover.
    hole = o.p // 2 - 1
    o.table[hole] = -1
    out.fill_(float("nan"))
    graphs["total"].replay()
    assert int(flags.sum()) == 256 and torch.isfinite(out).all()
    expected.fill_(float("nan"))
    o.bf(512, False, base, expected, torch.ones_like(flags), 2)
    assert torch.equal(out, expected)
    o.table[hole] = hole
    graphs["total"].replay()
    assert not flags.any() and torch.equal(clean, out)
    print(
        json.dumps(
            {
                "arm": arm,
                "tier": tier,
                "context": context,
                "rank": rank,
                "layer": layer,
                "flagged": marked,
                "hole_fallback": 256,
                "clean_restored": True,
                "uniform_l2": worst,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    assert base.SOURCE_SHA256 == FROZEN_HASH
    torch.set_num_threads(4)
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in sys.argv[2:]:
            for arm in sys.argv[1].split(","):
                check(arm, *map(int, spec.split(",")))
