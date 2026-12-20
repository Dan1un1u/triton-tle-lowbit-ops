"""Check the predeclared rounding alternatives on a fixed unscored development capture."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

BASE = Path(__file__).resolve().parent
OUT = BASE / "diagnostics" / "rounding" / "dev.json"
STYLES = (
    "half_floor",
    "shift_floor",
    "half_even",
    "integer_first",
    "key_pair",
    "page_pair",
    "lower_one",
    "lower_two",
    "lower_key",
    "lower_page",
    "subhalf",
)
DEPTHS = (3, 6)
CASES = [f"d{n}_{s}" for s in STYLES for n in DEPTHS]


def layer(row):
    return int(row["rank"]), int(row["layer"])


def validate(rows):
    with (BASE / "evidence" / "articles.ablation.csv").open(
        encoding="utf8", newline=""
    ) as f:
        anchors = {layer(r): r for r in csv.DictReader(f)}
    assert len(rows) == len(anchors) == 96
    assert [layer(r) for r in rows] == sorted(anchors)
    maximum = 0.0
    for r in rows:
        baseline = anchors[layer(r)]
        assert int(baseline["queries"]) == 192 and int(baseline["context"]) == 32768
        for kind in ("frozen", "ideal"):
            x = r["stats"][kind]
            assert math.isfinite(x["norm"]) and x["norm"] > 0
            assert set(x["error"]) == set(CASES)
            assert all(math.isfinite(u) and u >= 0 for u in x["error"].values())
        measured = math.sqrt(r["anchor_err"] / r["anchor_norm"])
        maximum = max(maximum, measured)
        assert measured < 0.01
        x = r["stats"]["frozen"]
        prereg = math.sqrt(x["error"]["d6_half_floor"] / x["norm"])
        # The reference table used FP32 accumulation; here we sum squared distances in FP64.
        assert math.isclose(x["norm"], float(baseline["all_sq_norm"]), rel_tol=4e-6)
        assert abs(prereg - float(baseline["all_l2"])) < 1.0e-5
        assert abs(measured - float(baseline["contract_l2"])) < 1.0e-5
    out = {"vs_device": maximum}
    for kind in ("frozen", "ideal"):
        sets = [r["stats"][kind] for r in rows]
        total = math.fsum(z["norm"] for z in sets)
        out[kind] = {}
        for key in CASES:
            current = [math.sqrt(z["error"][key] / z["norm"]) for z in sets]
            ref = key.split("_", 1)[0] + "_half_floor"
            out[kind][key] = {
                "combined": math.sqrt(math.fsum(z["error"][key] for z in sets) / total),
                "median": statistics.median(current),
                "worst": max(current),
                "better": sum(z["error"][key] < z["error"][ref] for z in sets),
                "failed": sum(t >= 0.01 for t in current),
            }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=OUT)
    a = p.parse_args()
    print(
        json.dumps(
            validate(json.loads(a.input.read_bytes())), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    main()
