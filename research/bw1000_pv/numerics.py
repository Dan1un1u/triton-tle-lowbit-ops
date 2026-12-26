"""Summarize complete (not sampled) PV replays. The command reads no activation files."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

N = 8192 * 32 * 128
CHUNKS = (16384, 24576, 32768)
EXPECTED = {(n, l) for n in CHUNKS for l in range(48)}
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


def combine(paths):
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
        assert len(d["tests"]) == 144 and {(t["keys"], t["layer"]) for t in d["tests"]} == EXPECTED
        for t in d["tests"]:
            assert t["dtype"] == "bf16" and t["tail"] == 256
            assert t["cache"] == {"q": [0, 0], "k": [0, 0], "v": [0, 0]}
            x = t["accuracy"][str(v)]
            assert x["elements"] == N and x["full_matches_ready"]
            assert x["missing_waves"] == 8192 and 0 <= x["rescued_waves"] <= 8192
            rows.append(dict(request=name, layer=t["layer"], keys=t["keys"], **x))
        reports[name] = dict(
            sha256=hashlib.sha256(raw).hexdigest(), **dist([x for x in rows if x["request"] == name])
        )
    assert len({x["sha256"] for x in reports.values()}) == 3
    ((v, binary, stage),) = source
    all_stats = dist(rows)
    chunks = {n: dist([x for x in rows if x["keys"] == n]) for n in CHUNKS}
    out = dict(variant=v, binary=binary, stage=stage, all=all_stats, by_request=reports, by_chunk=chunks)
    for k in ("same_l2", "missing_l2"):
        assert all_stats["metrics"][k]["maximum"] < 0.01, k
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    for key in ("base", "squad96", "lookup277"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    params = vars(a).copy()
    result = combine({k: v for k, v in params.items() if k != "out"})
    with a.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        result["variant"],
        result["all"]["count"],
        {k: round(100 * s["maximum"], 5) for k, s in result["all"]["metrics"].items()},
    )
