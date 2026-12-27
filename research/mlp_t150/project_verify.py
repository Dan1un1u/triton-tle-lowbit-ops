"""Find a single-row projection reduction that preserves the selected experts."""

import argparse
import json
import torch
import triton
import triton.language as tl
from torch.nn.functional import linear
from pathlib import Path
import micro as m
from router_bench import run
from router_projection import apply


@triton.jit
def _batched(X, W, Y, BN: tl.constexpr, BK: tl.constexpr, LAYOUT: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (128 // BN)
    n = pid % (128 // BN) * BN + tl.arange(0, BN)
    idx = tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.float32)
    for j in tl.static_range(2048 // BK):
        if LAYOUT == 0:
            k = j * BK + idx
        else:
            k = idx * (2048 // BK) + j
        x = tl.load(X + row * 2048 + k).to(tl.float32)
        w = tl.load(W + n[:, None] * 2048 + k[None, :]).to(tl.float32)
        acc += w * x[None, :]
    tl.store(Y + row * 128 + n, tl.sum(acc, 1))


def repro(x, w, bn, bk, warps, layout):
    y = torch.empty((len(x), 128), dtype=x.dtype, device=x.device)
    _batched[(len(x) * 128 // bn,)](x, w, y, bn, bk, layout, num_warps=warps)
    if not layout:
        for i in range(16):
            assert torch.equal(
                y[i : i + 1], apply(x[i : i + 1], w, bn, bk, warps, False)
            )
    return y


def summary(raw, cand):
    w, ids = run(raw, "torch")
    v, j = run(cand, "torch")
    return dict(
        diff=int((raw != cand).sum()),
        ids=int((ids != j).sum()),
        w=int((w != v).sum()),
        weight_l2=float((v - w).norm() / w.norm()),
        logits_l2=float((raw.float() - cand).norm() / raw.float().norm()),
        worst_weight=float((((v - w) ** 2).sum(1) / w.square().sum(1)).max().sqrt()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int)
    p.add_argument("--rows", type=int, default=1024)
    p.add_argument("--layers", default="0,1,2,3")
    a = p.parse_args()
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", weights_only=True, map_location="cpu"
    )
    stats = []
    for c in a.layers.split(","):
        data = m.load(a.rank, int(c))
        x = data.x[: a.rows].contiguous()
        w = layers[data.layer]["router_weight"].cuda()
        ref = torch.cat([linear(row, w) for row in x.split(1)])
        del data
        result = {}
        print("CHECK", c, "vs batch", summary(ref, linear(x, w)))
        for bn, bk, warps, layout in [
            (1, 2048, 1, 0),
            (1, 1024, 1, 0),
            (1, 512, 1, 0),
            (1, 256, 1, 0),
            (1, 128, 1, 0),
            (1, 64, 1, 0),
            (1, 2048, 2, 0),
            (1, 2048, 4, 0),
            (1, 2048, 8, 0),
            (1, 1024, 1, 1),
            (1, 512, 1, 1),
            (1, 256, 1, 1),
            (1, 128, 1, 1),
            (1, 64, 1, 1),
        ]:
            key = f"{bn}x{bk}w{warps}s{layout}"
            y = repro(x, w, bn, bk, warps, layout)
            result[key] = summary(ref, y)
        print(
            "RESULT",
            c,
            sorted([(v["diff"], k, v["ids"], v["w"]) for k, v in result.items()])[:6],
        )
        stats.append(dict(chunk=c, results=result))
        Path("/reports/rows.json").write_text(
            json.dumps(dict(args=vars(a), layers=stats))
        )


if __name__ == "__main__":
    main()
