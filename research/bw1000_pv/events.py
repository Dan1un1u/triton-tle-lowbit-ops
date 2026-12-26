"""Check the repeated HIP kernels and extract per-launch counters from pmc.py."""

import argparse
import json
import math
import statistics
from pathlib import Path


def summarize(d, *, split_by_lds=False):
    """Reject aliased kernel names unless distinct observed LDS allocations label every launch."""
    variants = d["variants"]
    assert __debug__ and variants[0] == 123 and len(set(variants)) == len(variants)
    assert d["size"] == 8192 * 32 * 128 * 2 and len(d["output"]) == len(variants)
    assert all(len(x) == 64 for x in d["output"])
    order = variants + variants + variants[::-1] + variants + variants[::-1]
    results = {v: {} for v in variants}
    symbols = {}
    allocations = {}
    assert "lds" in d["passes"]
    for k, test in d["passes"].items():
        assert test["code"] == 0 and test["verified"], k
        data = sorted(test["rows"], key=lambda x: int(x["Index"]))
        assert [int(x["Index"]) for x in data] == list(range(len(order)))
        for ident, row in zip(order, data, strict=True):
            assert int(row["wave_size"]) == 64
            assert symbols.setdefault(ident, row["KernelName"]) == row["KernelName"]
            if split_by_lds:
                size = int(row["lds"])
                assert size > 0 and allocations.setdefault(ident, size) == size

        def key(row):
            return (row["KernelName"], int(row["lds"]) if split_by_lds else None)

        by_id = {v: (symbols[v], allocations.get(v)) for v in variants}
        assert len(set(by_id.values())) == len(variants), "Do not pool compiler aliases"
        for v in variants:
            subset = [x for x in data if key(x) == by_id[v]]
            assert len(subset) == 5
            for event in test["metrics"].split():
                vals = [float(x[event]) for x in subset]
                assert all(math.isfinite(x) and x >= 0 for x in vals)
                entry = dict(median=statistics.median(vals), minimum=min(vals), maximum=max(vals))
                assert results[v].setdefault(event, entry) == entry
    report = dict(binary=d["library"], stage=d["stage"], symbols=symbols, metrics=results)
    if split_by_lds:
        report["lds_bytes"] = allocations
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--split-by-lds", action="store_true")
    a = p.parse_args()
    out = summarize(json.loads(a.input.read_bytes()), split_by_lds=a.split_by_lds)
    with a.output.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")
    for v, row in out["metrics"].items():
        print(v, {key: stat["median"] for key, stat in row.items()})
