"""Validate saved T150 group replay measurements. No accelerator required."""

import json
import math
from pathlib import Path
from statistics import median


def summarize(rows):
    base = median(x["metrics"]["b512"]["median_ms"] for x in rows)
    for key in rows[0]["metrics"]:
        records = [row["metrics"][key] for row in rows]
        ms = median(v["median_ms"] for v in records)
        l2 = math.sqrt(sum(v["error_sq"] for v in records) / sum(v["ref_sq"] for v in records))
        print(
            key,
            "ms",
            round(ms, 3),
            "speedup",
            round(base / ms, 4),
            "L2%",
            round(l2 * 100, 5),
            "max%",
            round(max(v["full_vs_bf"] for v in records) * 100, 5),
            "over1%",
            sum(v["full_vs_bf"] > 0.01 for v in records),
            "impl%",
            round(max(max(v.get("impl", 0), v.get("independent_impl", 0)) for v in records) * 100, 5),
            "rank diff",
            sum(v.get("different_page_ids", 0) for v in records),
            "ms by stage",
            {
                name: round(median(v["stages_ms"][name] for v in records), 3)
                for name in records[0]["stages_ms"]
            },
        )


def verify(data):
    for label, rows in data["runs"].items():
        for row in rows:
            for key, v in row["metrics"].items():
                assert len(v["ms"]) == 12 and median(v["ms"]) == v["median_ms"]
                assert all(0 < t < 10000 for t in v["ms"])
                assert v["reruns"] == 0
                assert math.isclose(v["full_vs_bf"], math.sqrt(v["error_sq"] / v["ref_sq"]))
                if key.startswith("g"):
                    assert v["impl"] < 0.01
                    if label in ("check", "verify", "speed"):
                        assert v["independent_impl"] < 0.01
                    assert "xi8," in data["ir"][key][1]
                else:
                    assert v["full_vs_bf"] < 0.001
                    assert "xbf16," in data["ir"][key][1]
    for n, layers in [(32768, [0, 8, 16, 24, 32, 40, 47]), (24576, [16])]:
        rows = [r for r in data["runs"]["check"] if r["context"] == n]
        assert len(rows) == len(layers) * 2 and {(r["layer"], r["rank"]) for r in rows} == {
            (layer, r) for layer in layers for r in (0, 1)
        }
        print(n)
        summarize(rows)
    print("BF16 controls")
    summarize(data["runs"]["bf"])


if __name__ == "__main__":
    verify(json.loads(Path(__file__).with_name("head_results.json").read_text()))
