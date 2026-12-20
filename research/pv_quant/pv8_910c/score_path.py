"""Offline CPU counterfactuals for the *upstream* score handoff, not PV validation.

The fixed panel has already been evaluated with C8 and the new integer PV.
This script reuses its actual Q/K codes and scales, varies the accumulator
conversion and always uses float32 Softmax and PV. It never scores questions.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

from contract import score_reference
from full_reference import init, load

import torch

CAPACITY = 32768
WIDTH = 128
STEPS = (256, 512, 1024, 2048)


def finger(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def pair(a, b):
    diff = (a - b).square().sum(dtype=torch.float64).item()
    size = b.square().sum(dtype=torch.float64).item()
    assert math.isfinite(diff) and math.isfinite(size) and size > 0
    return [diff, size]


@torch.inference_mode()
def case(job):
    root, record, rows, rejected = job
    rank = record["rank"]
    layer = record["layer"]
    path = root / f"pv-r{rank}"
    state = load(path / f"rows-{layer}-32768.pt")
    raw_k = load(path / f"key-{layer}.pt")
    raw_v = load(path / f"value-{layer}.pt")
    cache = load(path / f"cache-{layer}.pt")
    assert state["index"].equal(torch.arange(8192))
    assert len(rejected) == record["measures"]["s8"]["rejects"]
    assert finger(state["bf"]) == record["saved"]
    assert all(v == 0 for v in record["qkv_differences"].values())
    assert record["qkv"] == [
        finger(t) for t in (state["query"], raw_k, raw_v, cache["sk"], cache["sv"])
    ]
    selected = torch.arange(rows) * 8191 // (rows - 1)
    assert selected.unique().numel() == rows
    guard = torch.zeros((8, 128), dtype=torch.bool)
    if rejected:
        guard.flatten()[rejected] = True
    dst = {}
    clipped = {d: 0 for d in STEPS}
    total = 0
    clip_v = 0
    diverted = 0
    for g in range(2):
        def flat(k, g=g):
            return cache[k][:64, g].permute(0, 2, 1, 3).contiguous().view(CAPACITY, WIDTH).float()

        k, v = flat("k"), flat("v")
        sk, sv = (cache[n][g].float().reshape(-1) for n in ("sk", "sv"))
        assert (sk > 0).all() and (sv > 0).all()
        v0 = raw_v[:, g].float().contiguous()
        k0 = raw_k[:, g].float().contiguous()
        unbounded = (v0 / sv).round()
        assert unbounded.clamp(-127, 127).equal(v)
        clip_v += int((unbounded != v).sum())
        unlimited = (unbounded * sv).bfloat16().float()
        k1 = k * sk
        v1 = (v * sv).bfloat16().float()
        for h in range(g * 8, (g + 1) * 8):
            for ix in selected.split(96):
                end = CAPACITY - 8192 + ix[:, None]
                bad = torch.arange(CAPACITY)[None, :] > end
                reject = guard[h // 2, ix // 64, None]
                diverted += int(reject.sum())
                unguarded = ~(bad | reject)
                total += int(unguarded.sum())

                def prob(z):
                    return z.masked_fill(bad, -torch.inf).softmax(-1)

                q = state["query"][ix, h].float()
                qc = state["qc"][ix, h].float()
                qs = state["qs"][ix, h].reshape(-1, 1).float()
                dot = qc @ k.T
                inv = WIDTH ** -0.5
                original = prob((q @ k0.T) * inv)
                key = prob((q @ k1.T) * inv)
                full = dot * (qs * inv)
                exact = prob(full)
                # Hold C8's actual fallback selection fixed for all numerical controls.
                wide = prob(torch.where(reject, full, score_reference(dot, qs, True)))
                group = {
                    "reference": original @ v0,
                    "v_only": original @ v1,
                    "no_v_limit": original @ unlimited,
                    "k_only": key @ v0,
                    "qk": exact @ v0,
                    "qkv": exact @ v1,
                    "f16": wide @ v1,
                    "frozen": state["bf"][ix, h].float(),
                }
                for step in STEPS:
                    rounded = (dot / step).round()
                    scale = (qs * (step * inv)).half()
                    clamped = rounded.clamp(-128, 127)
                    clipped[step] += int(((rounded != clamped) & unguarded).sum())
                    if step == 1024:
                        y = (rounded.half() * scale).float()
                        group["unclipped"] = prob(torch.where(reject, full, y)) @ v1
                    y = (clamped.half() * scale).float()
                    if step == 1024:
                        assert y.equal(score_reference(dot, qs, False))
                    group["s8_" + str(step)] = prob(torch.where(reject, full, y)) @ v1
                for key_name, data in group.items():
                    target = dst.setdefault(
                        key_name, torch.empty(rows, 16, WIDTH, dtype=torch.float32)
                    )
                    target[torch.searchsorted(selected, ix), h] = data
    error = {k: pair(y, dst["reference"]) for k, y in dst.items() if k != "reference"}
    adjacent = {
        u + "-" + v: pair(dst[v], dst[u]) for u, v in (
            ("no_v_limit", "v_only"), ("k_only", "qk"), ("qk", "qkv"), ("qkv", "f16"), ("qkv", "s8_1024"),
            ("unclipped", "s8_1024"), ("frozen", "s8_1024")
        )
    }
    print("checked", layer, rank, rows, flush=True)
    return dict(rank=rank, layer=layer, rows=rows, measured=total, fallback=diverted,
                clipped=clipped, clip_v=clip_v, score=error, changes=adjacent, reference=record["saved"])


def main():
    import multiprocessing as mp
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel", type=Path)
    ap.add_argument("repair", type=Path)
    ap.add_argument("input", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--mode", choices=("pilot", "all", "stress"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    panel = json.loads(args.panel.read_bytes())
    correction = json.loads(args.repair.read_bytes())
    assert correction["completed"]
    assert panel["config"]["capture"] == correction["config"]["capture"]
    assert hashlib.sha256((args.input / "c8-result.json").read_bytes()).hexdigest() == panel["config"]["capture"]
    repairs = {(r["rank"], r["layer"]): r for r in correction["records"] if r["name"] == "s8"}
    work = []
    for z in panel["records"]:
        key = (z["rank"], z["layer"])
        reject = []
        if key in repairs:
            assert z["measures"]["s8"]["flags"] == repairs[key]["flags"]
            reject = repairs[key]["rejects"]
        if args.mode != "all" and key not in ((0, 6), (1, 36)):
            continue
        work.append((args.input, z, 8192 if args.mode == "stress" else 192, reject))
    assert len(work) == (96 if args.mode == "all" else 2)
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        processes=args.workers, initializer=init, initargs=(args.workers, args.threads, 12, 1)
    ) as pool:
        rows = pool.map(case, work, chunksize=1)
    assert len(rows) == len(work)
    data = dict(input=panel["config"]["capture"], rows=rows, mode=args.mode,
                source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
    print("PASS", len(rows), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep checks enabled")
    main()
