"""Model when refreshing a peer Gate shard can repay its traffic.

Source is a separate --placement-log diagnostic. We count bytes, not runtime.
Every policy except the upper bounds selects *before* observing the next
request. Both dies keep the same expert set; weight copies are bidirectional.
"""

import argparse
import json
from pathlib import Path
from statistics import mean
from gate_ownership import top, wide_tails
from placement_study import inputs, read

EXPERT = 768 * (2048 + 4)
ROW = 384 * 2
LAYERS = 48
N = LAYERS * 128
BREAK_EVEN = 2 * EXPERT // ROW
assert BREAK_EVEN == 4104


def demand(a, b):
    """Joint row traffic avoided by one cached TP slice on each die."""
    p, q = wide_tails(a, b, "wide4")
    assert 0 <= p <= a and 0 <= q <= b
    return (a - p, b - q)


def request(a, b, slices=4):
    assert len(a) == len(b) == 48 * slices
    left, right = [0] * N, [0] * N
    total = [0] * N
    for j, (x, y) in enumerate(zip(a, b)):
        assert sum(x) == sum(y) == 32768
        for i, (u, v) in enumerate(zip(x, y)):
            loc = 128 * (j % 48) + i
            r, t = demand(u, v)
            left[loc] += r
            right[loc] += t
            total[loc] += u + v
    return (left, right), [first + second for first, second in zip(left, right)], total


def select(score, k, global_pool):
    if global_pool:
        return top(score, k * LAYERS)
    return {
        i * 128 + e
        for i in range(LAYERS)
        for e in top(score[128 * i : 128 * (i + 1)], k)
    }


def bytes_for(work, active, arrivals):
    a, b = work
    flow0 = 4 * 48 * 32768 - sum(a[i] for i in active)
    flow1 = 4 * 48 * 32768 - sum(b[i] for i in active)
    assert min(flow0, flow1) >= 0
    return dict(loads=arrivals, rows=flow0 + flow1, peak=max(flow0, flow1))


def summary(rows):
    total = [x["rows"] * ROW + x["loads"] * EXPERT * 2 for x in rows]
    return dict(
        n=len(rows),
        mean_arrivals=mean(x["loads"] for x in rows),
        mean_both_tx_mib=mean(total) / 2**20,
        mean_both_load_mib=mean(x["loads"] for x in rows) * 2 * EXPERT / 2**20,
        mean_both_activations_mib=mean(x["rows"] for x in rows) * ROW / 2**20,
        peak_rank_mean_mib=mean(x["peak"] * ROW + x["loads"] * EXPERT for x in rows)
        / 2**20,
        maximum_both_tx_mib=max(total) / 2**20,
    )


def replay(work, cal, k):
    out = {}

    def fixed(key, scores, whole=False):
        keep = select(scores, k, whole)
        out[key] = summary([bytes_for(x, keep, 0) for x, _, _ in work])
        if whole:
            out[key]["n_by_layer"] = [
                sum(i // 128 == j for i in keep) for j in range(48)
            ]
        return keep

    initial = fixed("fixed", cal[2])
    fixed("fixed_saving", cal[1])
    fixed("budget", cal[2], True)
    fixed("budget_saving", cal[1], True)
    # A future-aware upper bound is diagnostic only, and never installed.
    perfect = [sum(vec) for vec in zip(*(x[1] for x in work))]
    fixed("hindsight", perfect)
    fixed("hindsight_global", perfect, True)
    out["oracle_each_no_copy"] = summary(
        [bytes_for(d, select(s, k, False), 0) for d, s, _ in work]
    )
    for decay in (0, 0.75):
        for horizon in (0, 1, 4, 16, 64):
            old = initial
            step = None
            data = []
            for obs, benefit, _ in work:
                if step is None:
                    choice = old
                else:
                    threshold = BREAK_EVEN / horizon if horizon else 0
                    score = [
                        v + (threshold if j in old else 0) for j, v in enumerate(step)
                    ]
                    choice = select(score, k, False)
                data.append(bytes_for(obs, choice, len(choice - old)))
                old = choice
                if step is None:
                    step = benefit
                else:
                    step = [decay * p + (1 - decay) * x for p, x in zip(step, benefit)]
            out[f"causal_decay{decay}_horizon{horizon}"] = summary(data)
    return out


def study(folder):
    meta, job, hot = inputs(folder)
    assert meta["placement_log"]
    (cases,) = read(folder / "diagnostic_rows.json").values()
    assert len(cases) == meta["samples"]

    def get(i):
        return [[r[0] for r in read(job / f"placement-{j}-{i}.json")] for j in (0, 1)]

    cal = request(*(x[:48] for x in get(0)), slices=1)
    assert select(cal[2], len(hot[0]), False) == {
        128 * i + e for i, v in enumerate(hot) for e in v
    }
    work = [request(*get(i + 2)) for i in range(len(cases))]
    return dict(
        probe=meta["head"],
        n=len(cases),
        mode=meta["tp_codec"],
        note="Both directions, Gate only. Excludes fixed startup, headers, fences, bookkeeping and the complete Down mirror. Hindsight and oracle are bounds, not selectable.",
        rows_per_weight_direction=EXPERT // ROW,
        row_bytes=ROW,
        peer_expert=EXPERT,
        by_budget={str(k): replay(work, cal, k) for k in (48, 64, 80, 96)},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    result = study(a.folder)
    a.output.write_text(json.dumps(result, allow_nan=False, indent=1) + "\n")
    for k, d in result["by_budget"].items():
        print(
            k,
            {
                n: round(x["mean_both_tx_mib"], 1)
                for n, x in d.items()
                if n
                in (
                    "fixed",
                    "budget",
                    "hindsight",
                    "causal_decay0_horizon0",
                    "causal_decay0.75_horizon4",
                )
            },
        )
