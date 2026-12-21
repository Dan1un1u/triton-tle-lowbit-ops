"""Cross both independently calibrated KV tables with the score handoff.

Only CPU arithmetic. Hold everything upstream and the C8 reject mask
fixed while changing calibration. No latency or model-quality claim.
"""

import hashlib
import json
from pathlib import Path

import torch
import contract
from contract import score_reference
from full_reference import init, load
from key_probe import EXPECTED, q_round
from score_path import CAPACITY, WIDTH, finger, pair

VALUE_TABLE = "56eac415dd221d665099288ee6fb8470f3730179a314a6596df83fb7f31222ce"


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
    buf = Path("/dev_v.json").read_bytes()
    assert hashlib.sha256(buf).hexdigest() == VALUE_TABLE
    value = json.loads(buf)
    key = json.loads(inp)
    assert all(value[n] == key[n] for n in ("capture", "request", "checkpoint"))
    v_spec = value["rows"][rank][layer]
    v_dev = torch.tensor(v_spec["values"], dtype=torch.bfloat16)
    assert v_spec["raw"] != record["qkv"][2] and finger(v_dev) == v_spec["quantized"]
    assert v_dev.shape == (2, 128) and v_dev.isfinite().all() and (v_dev > 0).all()
    rules = json.loads(Path("/plan.json").read_bytes())
    contract.FINE_PAGES = 6 if layer in rules["layers"]["32768"] else 3
    selected = torch.arange(rows) * 8191 // (rows - 1)
    assert selected.unique().numel() == rows
    guard = torch.zeros((8, 128), dtype=torch.bool)
    if rejected:
        guard.flatten()[rejected] = True
    dst = {}
    total = diverted = 0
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
        scale = new[g].float()
        new_k = (k0 / scale).round().clamp(-127, 127)
        sv_new = v_dev[g].float()
        new_v = (v0 / sv_new).round().clamp(-127, 127)
        v2 = (new_v * sv_new).bfloat16().float()
        ctr1 = contract.center_reference(v)
        ctr2 = contract.center_reference(new_v)
        for h in range(g * 8, (g + 1) * 8):
            for ix in selected.split(96):
                upper = CAPACITY - 8192 + ix[:, None]
                bad = torch.arange(CAPACITY)[None, :] > upper
                reject = guard[h // 2, ix // 64]
                diverted += int(reject.sum())
                total += int((~(bad | reject[:, None])).sum())
                inv = WIDTH ** -0.5
                q = state["query"][ix, h].float()

                def put(name, y):
                    if name not in dst:
                        dst[name] = torch.empty(rows, 16, WIDTH, dtype=torch.float32)
                    assert y.shape == (len(ix), WIDTH) and y.isfinite().all(), (rank, layer, name)
                    dst[name][torch.searchsorted(selected, ix), h] = y

                put("ideal", ((q @ k0.T) * inv).masked_fill(bad, -torch.inf).softmax(-1) @ v0)
                dot0 = state["qc"][ix, h].float() @ k.T
                qs0 = state["qs"][ix, h].float().reshape(-1, 1)
                qc, qs1 = q_round(q, scale)
                dot1 = qc @ new_k.T
                for use_dev, dot, qs in ((False, dot0, qs0), (True, dot1, qs1)):
                    label = "dev" if use_dev else "stock"
                    full = dot * (qs * inv)
                    for wide in (False, True):
                        scores = score_reference(dot, qs, wide).masked_fill(bad, -torch.inf)
                        name = ("f16_" if wide else "s8_") + label
                        # Intentionally retain C8's fixed row selection for both widths.
                        old = torch.where(reject[:, None], full.masked_fill(bad, -torch.inf), scores)
                        p = old.softmax(-1)
                        put(name + "_stock", p @ v1)
                        put(name + "_dev", p @ v2)
                        if use_dev or not wide:
                            for use_v, codes, step, center in (
                                (False, v, sv, ctr1),
                                (True, new_v, sv_new, ctr2),
                            ):
                                if use_v != use_dev:
                                    continue
                                out, _ = contract.guarded_reference(
                                    scores, dot, qs, codes, step, center, ix, reject, reject
                                )
                                put(name + "_pv", out)
    err = {name: pair(y, dst["ideal"]) for name, y in dst.items() if name != "ideal"}
    extra = {
        name: pair(dst[name + "_pv"], dst[name + ("_dev" if name.endswith("dev") else "_stock")])
        for name in ("s8_stock", "s8_dev", "f16_dev")
    }
    print("checked", layer, rank, rows, flush=True)
    return dict(rank=rank, layer=layer, rows=rows, measured=total, fallback=diverted,
                score=err, changes=extra, reference=record["saved"], dev=spec["scale"],
                value=v_spec["quantized"], depth=contract.FINE_PAGES)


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
