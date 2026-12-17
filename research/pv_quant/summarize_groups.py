"""Check the archived performance and numerical evidence before reporting medians."""

import json
from pathlib import Path
from statistics import median


def show(data):
    trials = {"group": 2, "layout": 2, "rolling": 2, "split": 2, "bfinal": 16, "bcheck": 1}
    for run, count in trials.items():
        assert len(data[run]) == count
        for row in data[run]:
            for name, v in row["metrics"].items():
                assert len(v["ms"]) == 16 and v["median_ms"] == median(v["ms"])
                assert v["rerun"] == 0
                if name != "bf":
                    assert v["sample_impl"] < 0.01
                ir = data["ir_per_variant"][name]
                assert "xi8," in ir[0] and ("xbf16," if name == "bf" else "xi8,") in ir[1]
    primary = data["bfinal"]
    for context, layers in [(32768, [0, 8, 16, 24, 32, 40, 47]), (24576, [16])]:
        rows = [x for x in primary if x["context"] == context]
        assert {(x["layer"], x["rank"]) for x in rows} == {(l, r) for l in layers for r in [0, 1]}
        base = median(x["metrics"]["bf"]["median_ms"] for x in rows)
        print(context, "variant ms speedup full_L2_pct max_full_L2_pct max_sample_impl_pct")
        for name in rows[0]["metrics"]:
            vals = [x["metrics"][name] for x in rows]
            ms = median(v["median_ms"] for v in vals)
            l2 = (sum(v["error_sq"] for v in vals) / sum(v["ref_sq"] for v in vals)) ** 0.5
            print(
                name,
                round(ms, 3),
                round(base / ms, 3),
                round(100 * l2, 4),
                round(100 * max(v["full_vs_bf"] for v in vals), 4),
                round(100 * max(v.get("sample_impl", 0) for v in vals), 5),
            )
    a = data["bcheck"][0]
    b = next(x for x in primary if all(x[k] == a[k] for k in ("rank", "context", "layer")))
    for name, v in a["metrics"].items():
        assert abs(b["metrics"][name]["full_vs_bf"] - v["full_vs_bf"]) < 1.0e-6
    for x in data["bgall"]:
        print(
            x["context"],
            x["trial"],
            {
                k: round(100 * v["l2"], 4)
                for k, v in x["metrics"].items()
                if k.startswith("greedy") or k in ("add", "halfbin")
            },
        )


if __name__ == "__main__":
    show(json.loads(Path(__file__).with_name("bucket_results.json").read_text()))
