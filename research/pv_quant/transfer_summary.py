"""Pick one route per layer across TP ranks and chunks using source only."""

import json
import sys
from collections import Counter
from math import sqrt

from pv_policy import resolve


def read(path):
    with open(path) as fh:
        rows = [json.loads(line) for line in fh if line.startswith('{"n":')]
    keys = {
        (n, l, r)
        for n in (16384, 24576, 32768)
        for l in range(48)
        if resolve("select", l, n) != "fast"
        for r in (0, 1)
    }
    assert len(rows) == len(keys)
    assert {(r["n"], r["layer"], r["rank"]) for r in rows} == keys
    return rows


def choose(rows):
    policy = []
    for layer in range(48):
        selected = [r for r in rows if r["layer"] == layer]
        if not selected:
            policy.append("A")
            continue

        def cost(arm, selected=selected):
            return sum(r["metrics"][arm][0] for r in selected)

        policy.append(min("ABCDE", key=cost))
    return "".join(policy)


def signed_layers(source, max_ratio=1.05):
    """Allow up to 5% relative increase in aggregate L2 on the tuning trace per chunk."""
    result = {}
    for n in (16384, 24576, 32768):
        rows = [r for r in source if r["n"] == n]
        budget = (max_ratio**2 - 1) * sum(r["metrics"]["A"][0] for r in rows)
        costs = {}
        for row in rows:
            layer, m = row["layer"], row["metrics"]
            costs[layer] = costs.get(layer, 0) + m["G"][0] - m["A"][0]
        keep = []
        for cost, layer in sorted((cost, layer) for layer, cost in costs.items()):
            if cost > budget:
                break
            keep.append(layer)
            budget -= cost
        result[n] = sorted(keep)
    return result


def summarize(rows, policy, routes):
    results = {}
    for n in (16384, 24576, 32768):
        part = [r for r in rows if r["n"] == n]
        metrics = {}
        for arm in "ABCDEFGH":

            def route(r, arm=arm, n=n):
                if arm == "F":
                    return policy[r["layer"]]
                if arm == "H":
                    return "G" if r["layer"] in routes[n] else "A"
                return arm

            values = [r["metrics"][route(r)] for r in part]
            s = [sum(t) for t in zip(*values)]
            metrics[arm] = [
                round(100 * sqrt(s[i] / s[j]), 5) for i, j in [(0, 1), (2, 3), (4, 1)]
            ]
        results[n] = {"cases": len(part), "percent": metrics}
    return results


if __name__ == "__main__":
    source = read(sys.argv[1])
    policy = choose(source)
    routes = signed_layers(source)
    print(
        json.dumps(
            {
                "policy": policy,
                "counts": dict(Counter(policy)),
                "routes": routes,
                "source": summarize(source, policy, routes),
                "records": summarize(read(sys.argv[2]), policy, routes),
            },
            allow_nan=False,
        )
    )
