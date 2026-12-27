"""Paired mean latency differences. Only model requests, not dispatch counters or traces."""

import argparse
import json
from pathlib import Path
import numpy as np

METRICS = ("prefill_s", "decode_s", "wall_s")


def deltas(control, trial, seed=29, reps=20000):
    assert len(control) == len(trial) > 0
    assert all(
        a["input_hash"] == b["input_hash"] and a["domain"] == b["domain"]
        for a, b in zip(control, trial)
    )
    assert len({a["input_hash"] for a in control}) == len(control)
    items = len(control)
    rng = np.random.default_rng(seed)
    indices = rng.integers(items, size=(reps, items))
    result = dict(
        n=items,
        same_tokens=sum(
            a["output_hash"] == b["output_hash"] for a, b in zip(control, trial)
        ),
    )
    for k in METRICS:
        a, b = (np.array([x[k] * 1000.0 for x in side]) for side in (control, trial))
        v = a - b
        result[k] = dict(
            control_ms=float(a.mean()),
            candidate_ms=float(b.mean()),
            saved_ms=float(v.mean()),
            faster=int((v > 0).sum()),
            ci_ms=np.percentile(v[indices].mean(1), [2.5, 97.5]).tolist(),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    ns = p.parse_args()
    values = json.loads(ns.file.read_text())
    assert len(values) == 2
    print(json.dumps(deltas(*values.values()), indent=2))
