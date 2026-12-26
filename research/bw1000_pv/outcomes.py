"""Join unprofiled scores to the worst complete PyTorch PV distance per prompt.

Exploratory only. Split by error within task, before looking at answers. Never
derive runtime thresholds or select a candidate from this cross-tabulation.
"""

import json
import math
from statistics import median

COUNTS = {"hotpot": 192, "squad": 96, "lookup": 96}


def split(rows):
    """Tie break by shard, then local index. The last quarter has highest L2."""
    first = sorted(rows, key=lambda r: (r["maximum"], r["shard"], r["index"]))
    assert len(first) >= 4 and len(first) % 4 == 0
    cut = len(first) * 3 // 4
    return first[:cut], first[cut:]


def describe(rows):
    errors = [r["maximum"] for r in rows]
    results = {}
    for arm in ("native", "frozen"):
        pairs = [(r["values"][arm], r["values"]["pv"]) for r in rows]
        lost = sum(a["correct"] and not b["correct"] for a, b in pairs)
        gained = sum(b["correct"] and not a["correct"] for a, b in pairs)
        fields = [int(round(8 * (b["fields"] - a["fields"]))) for a, b in pairs if "fields" in a]
        results[arm] = dict(
            hits=sum(a["correct"] for a, b in pairs),
            lost=lost,
            gained=gained,
            same_score=len(rows) - lost - gained,
            same_128=sum(a["output_hash"] == b["output_hash"] for a, b in pairs),
            field_delta=sum(fields),
            field_count=8 * len(fields),
        )
    return dict(
        n=len(rows),
        peak_pv_l2=dict(minimum=min(errors), median=median(errors), maximum=max(errors)),
        pv_hits=sum(r["values"]["pv"]["correct"] for r in rows),
        vs=results,
    )


def analyze(data, panel):
    assert "pv_only_l2" in data["fields"]
    col = data["fields"].index("pv_only_l2")
    paths = {(q["shard"], q["index"]): q for part in data["parts"] for q in part["requests"]}
    assert len(paths) == sum(len(p["requests"]) for p in data["parts"]) == sum(COUNTS.values())
    by_task = {k: [] for k in COUNTS}
    for item in panel["rows"]:
        m, v = item["meta"], item["values"]
        q = paths.pop((m["shard"], m["index"]))
        assert (m["input_hash"], m["domain"], v["pv"]["output_hash"]) == (
            q["input_hash"],
            q["domain"],
            q["output_hash"],
        )
        values = [row[col] for row in q["measurements"]]
        assert len(values) == 192 and all(math.isfinite(x) and x >= 0 for x in values)
        by_task[m["domain"]].append(dict(shard=m["shard"], index=m["index"], maximum=max(values), values=v))
    assert not paths and {k: len(rows) for k, rows in by_task.items()} == COUNTS
    result = {}
    pooled = [[], []]
    for task, rows in by_task.items():
        low, high = split(rows)
        result[task] = dict(other=describe(low), upper=describe(high))
        pooled[0].extend(low)
        pooled[1].extend(high)
    result["all"] = dict(other=describe(pooled[0]), upper=describe(pooled[1]))
    full = describe(pooled[0] + pooled[1])
    assert full["n"] == 384 and full["vs"]["frozen"]["field_count"] == 96 * 8
    for arm in full["vs"]:
        b = full["vs"][arm]
        assert full["pv_hits"] - b["hits"] == b["gained"] - b["lost"]
    return dict(total=full, within_task=result)


if __name__ == "__main__":
    import locate

    if not __debug__:
        raise RuntimeError("Enable assertions")
    x = analyze(locate.archived(), locate.read(locate.ROOT / "natural-1099-pairs.json"))
    print(json.dumps(x, allow_nan=False, indent=2))
