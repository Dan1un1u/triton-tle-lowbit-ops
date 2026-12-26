"""Locate a high-error output from either archived production panel and print its exact one-request replay range.

Reads only sanitized evidence, and never connects to a device. The example
command uses the Bash function in TRAJECTORY.md after a successful replay.
"""

import argparse
import json
from collections import defaultdict

import grid_check
from sensitive_check import ITEMS, METRICS, ROOT, SIZES, read, stats

TASKS = ("hotpot", "squad", "lookup")


def select(payload, *, task=None, keys=None, layer=None):
    assert list(ITEMS) == payload["fields"]
    for p in payload["parts"]:
        for q in p["requests"]:
            if task is not None and task != q["domain"]:
                continue
            for xs in q["measurements"]:
                b = dict(zip(ITEMS, xs, strict=True))
                if keys is not None and b["keys"] != keys:
                    continue
                if layer is not None and b["layer"] != layer:
                    continue
                yield dict(b, **{k: q[k] for k in ("shard", "index", "domain")})


def rank(rows, metric):
    if metric not in METRICS:
        raise ValueError("Unknown metric")
    # Stable order agrees with the last record selected by sensitive_check.stats on ties.
    return sorted(rows, key=lambda x: x[metric])[::-1]


def by_position(rows):
    """Return complete-tensor quantiles per layer and total KV, in that order."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["layer"], r["keys"]].append(r)
    return {where: stats(values) for where, values in sorted(groups.items())}


def archived(variant=1099):
    if variant != 1099:
        assert variant == read(ROOT / "b82h-release.json")["variant"]
    x = grid_check.load_many([ROOT / f"grid-{variant}-{i}.json" for i in range(6)])
    history = read(ROOT / "sensitive-1017.json") if variant == 1099 else None
    s = grid_check.analyze(x, history=history, variant=variant)
    # PCI bus IDs are integers while accumulating; JSON object keys are strings.
    assert json.loads(json.dumps(s, allow_nan=False)) == read(ROOT / f"grid-{variant}-summary.json")
    return x


def show(rows, metric, count, variant=1099):
    if not rows:
        raise ValueError("Empty selection")
    sels = rank(rows, metric)[:count]
    print(f"{len(rows)} complete outputs sorted by {metric}. All L2 values in percent.")
    print(
        "shard index task    layer total_KV shifted_heads repair_waves    same       PV    formula    actual"
    )
    for p in sels:
        print(
            f"{p['shard']:5d} {p['index']:5d} {p['domain']:<7} {p['layer']:5d} {p['keys']:8d}"
            f" {p['shifts']:13d} {p['waves']:12d}" + "".join(f" {p[k] * 100:9.5f}" for k in METRICS)
        )
    s, i = sels[0]["shard"], sels[0]["index"]
    command = "check_bw1000_grid" if variant == 1099 else "check_bw1000_guard"
    print(f"Recheck first row via TRAJECTORY.md in a new output folder: {command} {s} {i} {i + 1}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metric", choices=METRICS, default="pv_only_l2")
    ap.add_argument("--variant", type=int, default=1099, help="1099 or archived family 82 variant")
    ap.add_argument("--layer", type=int, help="Zero-based layer 0 to 47")
    ap.add_argument("--keys", type=int, choices=SIZES)
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument(
        "--cells", action="store_true", help="Print per-layer/KV aggregates as JSON, in fractions"
    )
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if (a.layer is not None and a.layer not in range(48)) or a.top < 1:
        ap.error("Expected a layer in 0..47 and a positive count")
    rows = list(select(archived(a.variant), task=a.task, keys=a.keys, layer=a.layer))
    if a.cells:
        records = [dict(layer=l, keys=n, **v) for (l, n), v in by_position(rows).items()]
        print(json.dumps(records, allow_nan=False))
    else:
        show(rows, a.metric, a.top, a.variant)


if __name__ == "__main__":
    main()
