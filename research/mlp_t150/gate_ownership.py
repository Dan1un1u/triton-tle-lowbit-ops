"""Optimistic Gate/Up scheduling budgets, with actual loads on each token owner.

All capacities are per die. Software traffic estimates do not measure HBM or link bytes.
No top list estimated on the evaluation inputs is installed in the model.
"""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def quantile(xs, p):
    return sorted(xs)[int(math.ceil(p * len(xs))) - 1]


def top(counts, n):
    return set(sorted(range(len(counts)), key=lambda i: (-counts[i], i))[:n])


def tails(x, y):
    a, b = x % 128, y % 128
    return (a, b) if a * b and a + b <= 128 else (0, 0)


def wide_tails(x, y, policy):
    a, b = x % 256, y % 256
    ok = a > 0 and b > 0 and a + b <= 256
    if policy == "wide5":
        ok = ok and max(a, b) <= 128
    if policy == "wide6":
        ok = ok and max(a, b) > 128
    if policy == "wide7":
        return (x, y) if x + y <= 256 else tails(x, y)
    return (a, b) if ok else tails(x, y)


def portions(a, b, policy):
    # Entry i is (how much of source i is assigned to the other die), one K half.
    if policy == "full":
        return [(0, 0)] * 128
    if policy == "unique":
        return list(zip(a, b))
    if policy == "tails":
        return [tails(x, y) for x, y in zip(a, b)]
    if policy in ("wide4", "wide5", "wide6", "wide7"):
        return [wide_tails(x, y, policy) for x, y in zip(a, b)]
    if policy.startswith("hot"):
        hot = top([x + y for x, y in zip(a, b)], int(policy[3:]))
        return [(0, 0) if i in hot else pair for i, pair in enumerate(zip(a, b))]
    raise ValueError(policy)


def costs(x, y, policy):
    moves = portions(x, y, policy)
    dirs = []
    for r, (a, b) in enumerate(((x, y), (y, x))):
        sizes = []
        for e, z in enumerate(moves):
            assert 0 <= z[r] <= a[e] and 0 <= z[1 - r] <= b[e]
            # The locally stored input projection now handles the other owner's tail.
            sizes.extend([a[e] + z[1 - r], a[e] - z[r]])
        dirs.append(
            dict(
                actual=sum(sizes),
                padded=sum((s + 127) // 128 * 128 for s in sizes),
                projected_tiles=sum((s + 255) // 256 for s in sizes),
                q_send=sum(z[1 - r] for z in moves) * 388,
                q_recv=sum(z[r] for z in moves) * 388,
                cold=sum(1 for z in moves if any(z)),
            )
        )
    assert sum(x["actual"] for x in dirs) == 131072
    return dirs


def make(root):
    a, b = [json.loads((root / f"sTile{i}.json").read_bytes()) for i in (0, 1)]
    totals = json.loads((root / "load0.json").read_bytes())
    assert len(totals) == 192 and len(a) == len(b) == 4
    for i, (x, y) in enumerate(zip(a, b)):
        assert x["layer"] == y["layer"] and x["chunk"] == y["chunk"] == i
        assert [u + v for u, v in zip(x["counts"], y["counts"])] == totals[
            i * 48 + x["layer"]
        ]
    reports = {}
    for k in ("full", "hot96", "hot80", "hot64", "hot48", "unique", "tails"):
        stats = [costs(x["counts"], y["counts"], k) for x, y in zip(a, b)]
        padded = mean(max(j["padded"] for j in pair) for pair in stats)
        speed = 1 if k == "full" else reports["full"]["mean_rows"] / padded
        reports[k] = dict(
            mean_rows=padded,
            ideal_ratio=speed,
            per_die_max_send_mib=mean(max(j["q_send"] for j in pair) for pair in stats)
            / 2**20,
            details=stats,
        )
    # How well would a first-chunk hot list predict the other three chunks?
    coverage = {}
    for n in (0, 32, 48, 64, 80, 96, 112, 128):
        samples = []
        for layer in range(48):
            hot = top(totals[layer], n)
            for ch in (1, 2, 3):
                c = totals[layer + ch * 48]
                samples.append(sum(c[i] for i in hot) / sum(c))
        # w13 [E,768,2048] and one FP32 scale per channel. Down mirror retained.
        coverage[n] = dict(
            coverage=mean(samples),
            worst=min(samples),
            miss_p95=quantile([1 - x for x in samples], 0.95),
            save_weight_GiB=(128 - n) * 48 * 768 * (2048 + 4) / 2**30,
        )
    return dict(die_pairs=reports, next_chunks=coverage)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent / "evidence"
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = make(a.root)
    a.output.write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")
    for name, d in result["die_pairs"].items():
        print(name, d["mean_rows"], d["ideal_ratio"], d["per_die_max_send_mib"])
