"""CPU-only check of the recorded live Prefill Attention outputs on 18 query positions per tensor.

This implementation uses captured logical page data and the mathematical rule,
with no Triton, graph, stage, layout conversion or device rounding intrinsics.
The independent FP64 comparison uses torch.softmax on natural logits.
"""

import json
import math
import sys
from pathlib import Path

from pv_policy import CONTEXTS, PLANS, resolve


def compute(d, arm):
    import torch

    n = d["context"]
    layer = d["layer"]
    rank = d["rank"]
    kind = resolve(arm, layer, n)
    assert d.get("live_arm") == arm
    positions = torch.tensor(d["positions"])
    assert torch.equal(d["full_q"][:, positions], d["q"])
    assert torch.equal(d["full_qs"][:, positions], d["qs"])
    pos = (n - 8192 + positions).repeat_interleave(8)
    page = pos // 128
    p = n // 128
    col = torch.arange(128)
    absolute = torch.arange(n)
    mask = absolute[None, :] > pos[:, None]
    answers, ideals, floats = [], [], []
    for h in range(2):
        qi = d["q"][h].reshape(-1, 128).float()
        qs = d["qs"][h].reshape(-1, 1)
        ki = d["k"][:, h].reshape(n, 128).float()
        ks = d["ks"][:, h].reshape(1, n)
        vi = d["v"][:, h].transpose(1, 2).contiguous().float()
        vs = d["vs"][:, h].reshape(p, 128)
        # Maximum raw integer magnitude is below 2**24.
        dot = qi @ ki.T
        logits = (dot.double() * qs.double() * ks.double() * d["scale"]).masked_fill(
            mask, -torch.inf
        )
        vd = vi.double() * vs.double()[:, :, None]
        ideals.append(logits.softmax(-1) @ vd.reshape(n, 128))
        scores = (
            (dot * ((qs * (math.log2(math.e) * d["scale"])) * ks))
            .masked_fill(mask, -torch.inf)
            .reshape(-1, p, 128)
        )
        val = vi * vs[:, :, None]
        if kind == "fast" or n <= 16384:
            running = scores.amax(-1).cummax(1).values
            local = torch.exp2(scores - running[:, :, None])
            cross = torch.exp2(running - running[:, -1:])
            num = (local.half().float() * cross[:, :, None]).reshape(
                -1, n
            ) @ val.half().float().reshape(n, 128)
            den = (local.sum(-1) * cross).sum(1, keepdim=True)
            fast = num / den
        if n >= 24576 or kind != "fast":
            w = torch.exp2(scores)
            den = w.sum((1, 2))[:, None]
        if n >= 24576:
            floats.append(
                (
                    w.bfloat16().float().reshape(-1, n)
                    @ val.bfloat16().float().reshape(n, 128)
                )
                / den
            )
        else:
            floats.append(fast)
        if kind == "fast":
            answers.append(fast)
            continue
        plan = PLANS[kind]
        assert plan.phase == 5 and plan.debias and not plan.float_interior
        ix = torch.arange(p)
        interior = (ix[None, :] >= plan.prefix) & (
            ix[None, :] <= page[:, None] - plan.suffix
        )
        factor = w.sum(-1).clamp_min(1.0e-30) / 1024
        edge = (
            torch.bmm(
                (w / factor[:, :, None]).half().float().transpose(0, 1),
                val.half().float(),
            ).transpose(0, 1)
            * factor[:, :, None]
        )
        scaled = w * vs[None, :, :]
        peak = scaled.amax(-1).clamp_min(1.0e-30)
        phase = (col * 5 % 16) * 16 + 8
        u = torch.div(
            (scaled * (65280.0 / peak[:, :, None]) + phase).round().to(torch.int32),
            256,
            rounding_mode="floor",
        ).clamp_(0, 255)
        v_bias = ((phase.double() - 128) @ vi.double() / 1024).round().float()
        raw = torch.bmm(u.float().transpose(0, 1), vi).transpose(0, 1) - v_bias
        mid = raw * (peak[:, :, None] / 255)
        answers.append(torch.where(interior[:, :, None], mid, edge).sum(1) / den)

    def join(x):
        return (
            torch.stack(x, 1)
            .reshape(len(positions), 8, 2, 128)
            .transpose(1, 2)
            .reshape(-1, 16, 128)
        )

    got = d["observed"].double()
    ref = join(answers).bfloat16().double()
    fp = join(ideals)
    old = join(floats).bfloat16().double()
    assert got.shape == ref.shape == fp.shape == (18, 16, 128)

    def err(x, y):
        e = float((x - y).square().sum())
        m = float(y.square().sum())
        assert math.isfinite(e + m) and m > 0
        return [math.sqrt(e / m), e, m]

    impl = err(got, ref)
    assert impl[0] < 0.01, (n, rank, layer, impl[0])
    return {
        "n": n,
        "l": layer,
        "r": rank,
        "arm": arm,
        "tier": kind,
        "impl": impl,
        "vs_ideal": err(got, fp),
        "simulated_frozen": err(old, fp),
        "q": len(positions),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    import torch

    torch.set_num_threads(4)
    path = Path(sys.argv[1])
    with torch.inference_mode():
        for n in CONTEXTS:
            for layer in (
                range(48) if len(sys.argv) < 4 else [int(x) for x in sys.argv[3:]]
            ):
                for rank in range(2):
                    record = torch.load(
                        path / f"pv-{n}-{rank}-{layer:02d}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                    assert (n, layer, rank) == (
                        record["context"],
                        record["layer"],
                        record["rank"],
                    )
                    print(
                        json.dumps(compute(record, sys.argv[2]), allow_nan=False),
                        flush=True,
                    )
