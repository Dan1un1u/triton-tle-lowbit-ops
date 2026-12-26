"""Join two fully audited live PyTorch grids on the same prompts and call sites.

These calls have the same identity but can see different hidden states in
the two models. Do not interpret the change as a fixed-input ablation.
"""

import json
import math
import statistics
from collections import defaultdict

import locate
from guard_review import CHECKS
from sensitive_check import ITEMS, METRICS, ROOT, read

RISK = {(shard, index) for shard, index, _, _ in CHECKS}


def quantiles(values):
    a = sorted(values)
    assert a and all(math.isfinite(v) and v >= 0 for v in a)
    return dict(
        median=statistics.median(a),
        p95=a[math.ceil(0.95 * len(a)) - 1],
        p99=a[math.ceil(0.99 * len(a)) - 1],
        maximum=a[-1],
        at_least_one_pct=sum(t >= 0.01 for t in a),
    )


def joined(a, b):
    def nodes(data):
        assert data["fields"] == list(ITEMS)
        requests = {}
        for part in data["parts"]:
            for item in part["requests"]:
                t = item["shard"], item["index"]
                assert t not in requests
                requests[t] = item
        return requests

    old, new = nodes(a), nodes(b)
    assert set(old) == set(new) == {(s, i) for s in range(6) for i in range(64)}
    for pos in sorted(old):
        x, y = old[pos], new[pos]
        assert (x["input_hash"], x["domain"]) == (y["input_hash"], y["domain"])

        def by_pos(d):
            r = {(t[0], t[1]): dict(zip(ITEMS, t, strict=True)) for t in d["measurements"]}
            assert len(r) == len(d["measurements"]) == 192
            return r

        left, right = by_pos(x), by_pos(y)
        assert left.keys() == right.keys()
        for k in sorted(left):
            yield (*pos, *k), left[k], right[k]


def describe(pairs):
    a, b = zip(*pairs)
    x, y = ([m["pv_only_l2"] for m in data] for data in [a, b])
    return dict(
        count=len(x),
        old=quantiles(x),
        new=quantiles(y),
        improved=sum(i > j for i, j in zip(x, y)),
        equal=sum(i == j for i, j in zip(x, y)),
        above_to_below=sum(i >= 0.01 > j for i, j in zip(x, y)),
        below_to_above=sum(i < 0.01 <= j for i, j in zip(x, y)),
        shifts=[sum(r["shifts"] for r in part) for part in (a, b)],
    )


def analyze(a, b):
    groups = defaultdict(list)
    examples = []
    query = defaultdict(list)
    for k, x, y in joined(a, b):
        value = (x, y)
        groups["all"].append(value)
        groups["diagnostic_prompts" if k[:2] in RISK else "other_prompts"].append(value)
        groups[f"kv{k[2]}"].append(value)
        groups[f"guard_{int(bool(x['shifts']))}{int(bool(y['shifts']))}"].append(value)
        query[k[:2]].append(value)
        if k in CHECKS or max(x["pv_only_l2"], y["pv_only_l2"]) >= 0.01:
            examples.append(dict(site=list(k), old=x, new=y))
    assert len(groups["all"]) == 73728 and len(groups["diagnostic_prompts"]) == 192 * len(RISK)
    peak = {
        k: [quantiles([max(r[j][k] for r in row) for row in query.values()]) for j in (0, 1)]
        for k in METRICS
    }
    return dict(
        groups={k: describe(rows) for k, rows in groups.items()}, peak_per_prompt=peak, examples=examples
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use Python without -O")
    v = read(ROOT / "b82h-release.json")["variant"]
    print(json.dumps(analyze(locate.archived(1099), locate.archived(v)), allow_nan=False, indent=2))
