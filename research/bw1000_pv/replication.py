"""Compare two *single-card* complete panels with identical prompts, without pooling them."""

import argparse
import collections
import json
import math
import statistics
from pathlib import Path

import stage


def check_panel(data):
    rows = data["rows"]
    assert len(rows) == len({r["meta"]["input_hash"] for r in rows}) == 384
    assert [(r["meta"]["shard"], r["meta"]["index"]) for r in rows] == [
        (s, i) for s in range(6) for i in range(64)
    ]
    receipt = {x["arm"]: x for x in data["receipts"]}
    assert len(data["receipts"]) == len(receipt) == 4 and set(receipt) == set(stage.ARMS)
    bus = receipt["pv"]["board"]
    for r in receipt.values():
        assert r["n"] == 384 and r["graphs"] == 384 * 127 and r["forced_tokens"] == 0
        assert r["cases"] == receipt["pv"]["cases"] and r["board"] == bus
        assert r["graph_mode"] == "FULL_DECODE_ONLY" and r["lengths"] == [32768, 8192, 128]
    for row in rows:
        m = row["meta"]
        assert m["board"] == bus and m["cases"] == receipt["pv"]["cases"]
        assert set(row["values"]) == set(stage.ARMS)
        for vals in row["values"].values():
            assert vals["correct"] in (True, False)
            assert len(vals["output_hash"]) == 64 and all(
                math.isfinite(vals[k]) and vals[k] > 0 for k in stage.TIMES
            )
    return receipt


def compare(first, repeat):
    assert __debug__
    a, b = map(check_panel, (first, repeat))
    x, y = first["rows"], repeat["rows"]
    assert a["pv"]["board"] != b["pv"]["board"]
    for i, j in zip(x, y, strict=True):
        assert {k: v for k, v in i["meta"].items() if k != "board"} == {
            k: v for k, v in j["meta"].items() if k != "board"
        }
    result = dict(
        distinct_prompts=len(x),
        boards=[a["pv"]["board"], b["pv"]["board"]],
        policy=a["pv"]["policy"],
        binary=a["pv"]["binary"],
        arms={},
        by_card=[],
    )
    for arm in stage.ARMS:
        for field in (
            "stage",
            "policy",
            "binary",
            "coverage",
            "control",
            "solution",
            "capture",
            "sampling",
            "cases",
        ):
            assert a[arm][field] == b[arm][field], (arm, field)
        exact = 0
        flips = [0, 0]
        detail = collections.Counter()
        for i, j in zip(x, y, strict=True):
            p, q = i["values"][arm], j["values"][arm]
            if p["output_hash"] == q["output_hash"]:
                exact += 1
                for name in ("correct", "token_f1", "fields", "response_tokens"):
                    assert p.get(name) == q.get(name), name
            else:
                detail[i["meta"]["domain"]] += 1
            if p["correct"] != q["correct"]:
                flips[int(q["correct"])] += 1
        result["arms"][arm] = dict(
            matching_128_tokens=exact,
            different_generation_by_task=dict(detail),
            hit_to_miss=flips[0],
            miss_to_hit=flips[1],
        )
    for panel in (x, y):
        stats = {}
        for other in ("bf16", "native", "frozen"):
            stats[other] = {}
            for k in stage.TIMES:

                def sums(rows):
                    xs = [r["values"][other][k] for r in rows]
                    ys = [r["values"]["pv"][k] for r in rows]
                    return sum(xs) / sum(ys)

                by_shard = [sums(panel[64 * i : 64 * i + 64]) for i in range(6)]
                delta = [1000 * (r["values"][other][k] - r["values"]["pv"][k]) for r in panel]
                stats[other][k] = dict(
                    ratio=sums(panel),
                    per_shard=by_shard,
                    positive_deltas=sum(t > 0 for t in delta),
                    median_saving_ms=statistics.median(delta),
                    min_saving_ms=min(delta),
                )
        result["by_card"].append(dict(bus=panel[0]["meta"]["board"], pv_relative_to=stats))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable integrity checks")
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "replica"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            compare(json.loads(a.primary.read_bytes()), json.loads(a.replica.read_bytes())),
            indent=2,
            allow_nan=False,
        )
    )
