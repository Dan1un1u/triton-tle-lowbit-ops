"""Validate saved graph traces and summarize by timing boundary."""

import json
import math
from pathlib import Path
from statistics import median


def check(record):
    for name, v in record["metrics"].items():
        assert len(v["ms"]) == 12 and median(v["ms"]) == v["median_ms"]
        assert all(0 < t < 1000 for t in v["ms"])
        assert v["reruns"] == 0
        assert math.isclose(v["full_vs_bf"], math.sqrt(v["error_sq"] / v["ref_sq"]))
        if not name.startswith("b"):
            assert max(v["impl"], v["independent_impl"]) < 0.01
            assert all("xi8," in line for line in v["ir"][:2]) and len(v["ir"]) >= 2
        else:
            assert v["full_vs_bf"] == 0
            assert "xbf16," in v["ir"][1]


def summarize(rows):
    names = list(rows[0]["metrics"])
    base = median(row["metrics"][names[0]]["median_ms"] for row in rows)
    for key in names:
        values = [row["metrics"][key] for row in rows]
        ms = median(v["median_ms"] for v in values)
        pooled = math.sqrt(sum(v["error_sq"] for v in values) / sum(v["ref_sq"] for v in values))
        pct = [v["full_vs_bf"] * 100 for v in values]
        same = max(max(v.get("impl", 0.0), v.get("independent_impl", 0.0)) for v in values)
        print(
            key,
            round(ms, 3),
            round(base / ms, 4),
            round(100 * pooled, 4),
            round(median(pct), 4),
            round(max(pct), 4),
            sum(x > 1 for x in pct),
            round(100 * same, 5),
            sum(x.get("different_page_ids", 0) for x in values),
        )


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("ceiling_results.json").read_text())
    for name, rows in data["runs"].items():
        for row in rows:
            check(row)
        for n in sorted({r["context"] for r in rows}, reverse=True):
            batch = [r for r in rows if r["context"] == n]
            if name == "verify" and n == 32768:
                assert {(r["rank"], r["layer"]) for r in batch} == {
                    (r, l) for r in [0, 1] for l in [0, 8, 16, 24, 32, 40, 47]
                }
            print(name, n, len(batch), "ms speedup pooled% median% max% above1% impl% differing_ids")
            summarize(batch)
