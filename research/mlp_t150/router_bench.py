"""Validate TopK alone with all 48 layers of final decode."""

import argparse
from pathlib import Path
import json
import torch
import micro as m
import decode_routing as dr
from ixformer.inference import functions as ixf


def run(logit, mode):
    if mode.startswith("matched"):
        return dr.matched(logit, int(mode[-1]))
    if mode == "direct" or mode == "softmax":
        return dr.direct(logit, mode == "softmax")
    w, ids = ixf.moe_topk_softmax(logit.float(), 8, renormalize=mode == "vendor")
    if mode == "torch":
        w = w / w.sum(-1, keepdim=True)
    elif mode.startswith("triton"):
        w = dr.normalize(w, int(mode[-1]))
    return w, ids


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int)
    a = p.parse_args()
    layers = torch.load(
        f"/fixtures/decode-r{a.rank}.pt", map_location="cpu", weights_only=True
    )
    xs = [d["logits"].cuda() for d in layers]
    assert len(xs) == 48 and xs[0].shape == (1, 128)
    weights = torch.cat([d["weights"] for d in layers])
    ids = torch.cat([d["ids"] for d in layers])
    print(
        "CHECK",
        "shapes",
        xs[0].shape,
        xs[0].dtype,
        layers[0]["router_weight"].dtype,
        weights.dtype,
    )
    times = {}
    report = {}
    for mode in (
        "torch",
        "vendor",
        "triton0",
        "triton1",
        "triton2",
        "direct",
        "softmax",
        "matched0",
        "matched1",
        "matched2",
    ):
        fn = times[mode] = lambda mode=mode: [run(x, mode) for x in xs]
        w, k = map(lambda y: torch.cat(y).cpu(), zip(*fn()))
        values = torch.abs(w - weights)
        report[mode] = {
            "id_mismatch": int((ids != k).sum()),
            "weight_mismatch": int((w != weights).sum()),
            "max": float(values.max()),
            "rms": float(values.norm() / weights.norm()),
        }
        print("CHECK", mode, report[mode])
    timings = m.paired(times, 41, inner=2)
    us = {k: round(v["ms"] * 1000.0 / 48, 4) for k, v in timings.items()}
    print("RESULT", us)
    Path("/reports/rows.json").write_text(
        json.dumps(dict(rank=a.rank, errors=report, us=us, raw=timings))
    )


if __name__ == "__main__":
    main()
