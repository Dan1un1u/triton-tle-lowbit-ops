"""Offline K calibration and Q folding on one held-out C8 prefill input.

Reuse score_path's tensor identities and the true overflow mask. Counters
for the alternative scales are simulations. Never use evaluation tensors
to build the development table. No new kernel, latency or task result here.
"""

import hashlib
import json
from pathlib import Path

import torch

from full_reference import init, load
from contract import score_reference
from score_path import CAPACITY, WIDTH, finger, pair

EXPECTED = "a2cf0c9d9412bc332bffd49e032f70e9e2c39d9aed3a69310ae1db83ba91b18a"


def q_round(q, scale):
    weighted = q * scale
    step = weighted.abs().amax(-1, keepdim=True) * (1.0 / 127)
    step = torch.where(step > 0, step, 1.0)
    return (weighted / step).round().clamp(-127, 127), step


@torch.inference_mode()
def case(job):
    root, record, rows, rejected = job
    rank, layer = record["rank"], record["layer"]
    base = root / f"pv-r{rank}"
    state = load(base / f"rows-{layer}-32768.pt")
    raw_k = load(base / f"key-{layer}.pt")
    raw_v = load(base / f"value-{layer}.pt")
    cache = load(base / f"cache-{layer}.pt")
    assert state["index"].equal(torch.arange(8192))
    assert len(rejected) == record["measures"]["s8"]["rejects"]
    assert finger(state["bf"]) == record["saved"]
    assert all(v == 0 for v in record["qkv_differences"].values())
    assert record["qkv"] == [
        finger(t) for t in (state["query"], raw_k, raw_v, cache["sk"], cache["sv"])
    ]
    inp = Path("/dev_k.json").read_bytes()
    assert hashlib.sha256(inp).hexdigest() == EXPECTED
    spec = json.loads(inp)["ranks"][rank][layer]
    assert spec["activation"] != record["qkv"][1]
    new = torch.tensor(spec["values"], dtype=torch.bfloat16)
    assert new.shape == (2, 128) and finger(new) == spec["scale"]
    assert (new > 0).all() and new.isfinite().all()
    selected = torch.arange(rows) * 8191 // (rows - 1)
    assert selected.unique().numel() == rows
    guard = torch.zeros((8, 128), dtype=torch.bool)
    if rejected:
        guard.flatten()[rejected] = True
    dst = {}
    total = rejected_rows = qdiff = kdiff = 0
    clipped, logits, heads = {}, {}, []
    for g in range(2):
        def flat(name, g=g):
            return cache[name][:64, g].permute(0, 2, 1, 3).contiguous().view(CAPACITY, WIDTH).float()

        k0 = raw_k[:, g].float().contiguous()
        v0 = raw_v[:, g].float().contiguous()
        k, v = flat("k"), flat("v")
        sk, sv = (cache[n][g].float().reshape(-1) for n in ("sk", "sv"))
        assert (sk > 0).all() and (sv > 0).all()
        assert ((v0 / sv).round().clamp(-127, 127) == v).all()
        v1 = (v * sv).bfloat16().float()
        tests = {
            "stock": sk,
            "dev": new[g].float(),
            "raised": torch.maximum(new[g].float(), sk),
            "reserve": (new[g].float() * 1.25).bfloat16().float(),
        }
        codes, restored = {}, {}
        for tag, scale in tests.items():
            raw_code = (k0 / scale).round()
            code = raw_code.clamp(-127, 127)
            if tag == "stock":
                kdiff += int((k != code).sum())
                # Use the actual issued K even if edge rounding is different.
                code = k
            codes[tag] = code
            restored[tag] = code * scale
            clipped[tag] = clipped.get(tag, 0) + int((raw_code.abs() > 127).sum())
            logits[tag] = logits.get(tag, 0)
        heads.append(pair(restored["stock"], k0))
        unrestricted = (k0 / sk).round() * sk
        for h in range(g * 8, (g + 1) * 8):
            for ix in selected.split(96):
                q = state["query"][ix, h].float()
                limit = CAPACITY - 8192 + ix[:, None]
                bad = torch.arange(CAPACITY)[None, :] > limit
                reject = guard[h // 2, ix // 64, None]
                valid = ~(bad | reject)
                total += int(valid.sum())
                rejected_rows += int(reject.sum())
                inv = WIDTH ** -0.5

                def output(name, x, value=v0):
                    if name not in dst:
                        dst[name] = torch.empty(rows, 16, WIDTH, dtype=torch.float32)
                    target = dst[name]
                    y = x.masked_fill(bad, -torch.inf).softmax(-1) @ value
                    target[torch.searchsorted(selected, ix), h] = y

                output("ideal", (q @ k0.T) * inv)
                output("stock_unbounded", (q @ unrestricted.T) * inv)
                for tag, scale in tests.items():
                    output(tag + "_k", (q @ restored[tag].T) * inv)
                    qc, qs = q_round(q, scale)
                    if tag == "stock":
                        y = state["qc"][ix, h].float()
                        assert qs.equal(state["qs"][ix, h].reshape(-1, 1).float())
                        assert (qc - y).abs().max() <= 1
                        qdiff += int((qc != y).sum())
                        qc = y
                    dot = qc @ codes[tag].T
                    full = dot * (qs * inv)
                    score = torch.where(reject, full, score_reference(dot, qs, False))
                    rounded = (dot / 1024).round()
                    logits[tag] += int((((rounded > 127) | (rounded < -128)) & valid).sum())
                    output(tag + "_qk", full)
                    output(tag + "_quant", score)
                    output(tag + "_cache", score, v1)
    err = {n: pair(t, dst["ideal"]) for n, t in dst.items() if n != "ideal"}
    changes = {"clip": pair(dst["stock_k"], dst["stock_unbounded"])}
    for tag in tests:
        changes[tag + "_fold"] = pair(dst[tag + "_qk"], dst[tag + "_k"])
        changes[tag + "_format"] = pair(dst[tag + "_quant"], dst[tag + "_qk"])
    print("checked", layer, rank, rows, flush=True)
    return dict(rank=rank, layer=layer, rows=rows, measured=total, fallback=rejected_rows,
                q_mismatch=qdiff, k_mismatch=kdiff, k_clipped=clipped, s8_clipped=logits, heads=heads,
                score=err, changes=changes, reference=record["saved"], dev=spec["scale"])


def main():
    import argparse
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
