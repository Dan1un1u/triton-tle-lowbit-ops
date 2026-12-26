"""Curve of accuracy and deployment cost versus protected causal window."""

import argparse
import json
from pathlib import Path

import torch
from bench_five import paired
from operator_base import Fixture
from pv_op import Candidate
from pv_ref import check
from pv_stage import Native


@torch.no_grad()
def sweep(f, api, var, widths, rounds):
    old = f.frozen(True).clone()
    funcs = {"frozen_full": lambda: f.frozen(True)}
    candidates = {w: Candidate(f, api, w, var) for w in widths}
    report = {}
    for w, c in candidates.items():
        funcs[str(w)] = c
        y = c().clone()
        assert y.isfinite().all() and torch.equal(y, c(False))
    assert torch.equal(old, f.frozen(True))
    timing, _ = paired(funcs, burst=2, rounds=rounds)
    for w, c in candidates.items():
        metrics = check(f, c)
        assert metrics["same_l2"] < 0.01 and metrics["full_matches_ready"]
        report[w] = metrics
        print(
            f.keys,
            f.layer,
            w,
            round(timing["median_us"][str(w)], 2),
            round(100 * metrics["pv_only_l2"], 5),
            flush=True,
        )
    return dict(keys=f.keys, layer=f.layer, accuracy=report, time=timing, cache=f.cache_check)


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", type=int, required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 45, 47])
    p.add_argument("--keys", type=int, nargs="+", default=[32768])
    p.add_argument("--widths", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    p.add_argument("--rounds", type=int, default=9)
    a = p.parse_args()
    assert __debug__ and torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    api = Native()
    data = dict(args=vars(a), binary=api.digest, stage=api.source, tests=[], dtype="bf16")
    for n in a.keys:
        for layer in a.layers:
            f = Fixture(layer, n, torch.bfloat16, vendor=False)
            data["tests"].append(sweep(f, api, a.variant, a.widths, a.rounds))
            Path("windows.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
            del f


if __name__ == "__main__":
    run()
