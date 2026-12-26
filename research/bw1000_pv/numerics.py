"""Summarize complete (not sampled) PV replays. The command reads no activation files."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from risk import first_layers

N = 8192 * 32 * 128
CHUNKS = (16384, 24576, 32768)
ALL = (8192, *CHUNKS)
STATS = (
    "same_l2",
    "pv_only_l2",
    "exponent_l2",
    "scale_l2",
    "algorithm_l2",
    "actual_l2",
    "frozen_l2",
    "missing_l2",
)


def dist(rows):
    metrics = {}
    for k in STATS:
        pts = [x[k] for x in rows]
        assert all(math.isfinite(x) and x >= 0 for x in pts)
        worst = max(rows, key=lambda x: x[k])
        metrics[k] = dict(
            maximum=worst[k],
            median=statistics.median(pts),
            p95=sorted(pts)[math.ceil(len(pts) * 0.95) - 1],
            over_budget=sum(x >= 0.01 for x in pts),
            worst=[worst["request"], worst["keys"], worst["layer"]],
        )
    return dict(
        count=len(rows),
        elements=len(rows) * N,
        metrics=metrics,
        normal_rescues=sum(x["rescued_waves"] for x in rows),
    )


def combine(paths, all_chunks=False):
    keys = ALL if all_chunks else CHUNKS
    protected = []
    expected = {(n, l) for n in keys for l in range(48)}
    unused = []
    assert __debug__ and set(paths) == {"base", "squad96", "lookup277"}
    rows = []
    reports = {}
    source = set()
    for name, file in paths.items():
        raw = file.read_bytes()
        d = json.loads(raw)
        (v,) = d["args"]["variants"]
        assert d["verified"] and d["args"]["verify"] and d["args"]["tail"] == 256
        source.add((v, d["binary"], d["stage"]))
        assert (
            len(d["tests"]) == len(expected) and {(t["keys"], t["layer"]) for t in d["tests"]} == expected
        )
        for t in d["tests"]:
            assert t["dtype"] == "bf16" and t["tail"] == 256
            assert t["cache"] == {"q": [0, 0], "k": [0, 0], "v": [0, 0]}
            x = t["accuracy"][str(v)]
            assert x["elements"] == N and x["full_matches_ready"]
            assert x["missing_waves"] == 8192 and 0 <= x["rescued_waves"] <= 8192
            assert x["same_l2"] < 0.01 and x["missing_l2"] < 0.01
            # Exercise even first-chunk alternatives not used by the model.
            # Never count those outputs towards the deployed-path result.
            used = t["keys"] != 8192 or t["layer"] in first_layers(v)
            if not used:
                assert 0 <= t["frozen124_l2"] < 0.01
                protected.append(t["frozen124_l2"])
            (rows if used else unused).append(dict(request=name, layer=t["layer"], keys=t["keys"], **x))
        reports[name] = dict(
            sha256=hashlib.sha256(raw).hexdigest(), **dist([x for x in rows if x["request"] == name])
        )
    assert len({x["sha256"] for x in reports.values()}) == 3
    ((v, binary, stage),) = source
    all_stats = dist(rows)
    chunks = {n: dist([x for x in rows if x["keys"] == n]) for n in keys}
    out = dict(variant=v, binary=binary, stage=stage, all=all_stats, by_request=reports, by_chunk=chunks)
    if unused:
        out["excluded_first_alternatives"] = dist(unused)
        out["frozen124_count"] = len(protected)
        out["frozen124_max_l2"] = max(protected)
    for k in ("same_l2", "missing_l2"):
        assert all_stats["metrics"][k]["maximum"] < 0.01, k
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--all-chunks", action="store_true")
    for key in ("base", "squad96", "lookup277"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    params = vars(a).copy()
    result = combine({k: params[k] for k in ("base", "squad96", "lookup277")}, a.all_chunks)
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        result["variant"],
        result["all"]["count"],
        {k: round(100 * s["maximum"], 5) for k, s in result["all"]["metrics"].items()},
    )
