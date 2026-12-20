"""Locate concentrated recovery work, then check timed graph replays independently."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import median

BASE = Path(__file__).resolve().parent
REPORT = BASE / "diagnostics" / "repair"
ORIGINAL = "25c8fa1bd896004c6a18f25e05000ace96179ff522d09787987a1fee5e3af4ae"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def sources():
    d = BASE / "diagnostics" / "mixed"
    with (d / "downstream.csv").open(encoding="utf8", newline="") as f:
        pairs = {r["item"]: r for r in csv.DictReader(f)}
    assert len(pairs) == 387
    requests = {s: 0 for s in pairs}
    per_input = Counter()
    calls = Counter()
    hot = Counter()
    with gzip.open(d / "downstream_layers.csv.gz", "rt", newline="") as f:
        for row in csv.DictReader(f):
            item = row["item"]
            per_input[item] += 1
            count = int(row["rejects"])
            assert 0 <= count <= 1024
            requests[item] += count
            if count:
                key = (int(row["rank"]), int(row["layer"]), int(row["context"]))
                calls[key] += 1
                hot[key] += count
    assert set(per_input) == set(pairs) and set(per_input.values()) == {288}
    return pairs, requests, calls, hot


def locate():
    pairs, counts, seen, blocks = sources()
    values = sorted(counts.values())
    result = {
        "yes": sum(v > 0 for v in values),
        "total": len(values),
        "peak": values[-1],
        "median": median(values),
        "calls": sum(seen.values()),
        "tiles": sum(values),
        "by_rank_layer_context": [
            dict(rank=r, layer=l, ctx=c, calls=seen[r, l, c], tiles=blocks[r, l, c])
            for r, l, c in sorted(blocks)
        ],
        "bins": [],
    }
    for lo, hi in ((0, 0), (1, 8), (9, 32), (33, 64), (65, 128), (129, 256), (257, 3072)):
        rows = [pairs[k] for k, v in counts.items() if lo <= v <= hi]
        if rows:
            result["bins"].append({
                "range": [lo, hi], "n": len(rows),
                **{m: median(float(r[m + "_prefill_ms"]) for r in rows)
                   for m in ("c8", "pv8")},
            })
    assert sum(x["n"] for x in result["bins"]) == len(pairs)
    return result


def replay(d, previous="peak"):
    old = load(BASE / "diagnostics" / "boundary" / (previous + ".json"))
    assert d["completed"] and d["source"] == ORIGINAL
    assert old["kernels"] == d["kernels"]
    cfg = d["config"]
    for key, v in old["config"].items():
        if key != "rounds":
            assert cfg[key] == v, key
    spans = cfg["spans"]
    assert spans[0] == 32 and cfg["rounds"] % len(spans) == 0
    assert len(spans) == len(set(spans)) and cfg["rounds"] > 0
    if spans == [32, 1, 24, 48]:
        import tempfile
        from repair_order_test import stage

        # Rebuild both launcher sources to verify what ran. The third digest
        # is checked at run time before loading the private C8-derived body.
        with tempfile.TemporaryDirectory() as parent:
            temp = Path(parent) / "transformed"
            stage(BASE, temp)
            assert cfg["replay"] == digest(temp / "repair_replay.py")
            assert cfg["repair"] == {
                k: digest(temp / k) for k in ("guard_workers.py", "repair_device.py", "repair_order.py")
            } | {"private_repair.py": "487cdeb7c7018c8bbc999cc420fb792765c25de2a0d4b386bc4638a5723b5945"}
    else:
        assert cfg["replay"] == digest(BASE / "repair_replay.py")
        assert cfg["repair"] == {
            k: digest(BASE / k) for k in ("guard_workers.py", "repair_device.py")
        }
        assert min(spans) > 0 and all(32 % z == 0 for z in spans)
    assert set(d["hits"]) == {"s8", "three"}
    for lst in d["hits"].values():
        assert sorted(set(lst)) == sorted(spans[1:])
    a = {k: z for z in old["records"] if (k := z["rank"]) in (0, 1) and z["layer"] == 2}
    required = {(r, n) for r in (0, 1) for n in d["hits"]}
    rows = []
    for item in d["records"]:
        rank, name = item["rank"], item["name"]
        required.remove((rank, name))
        src = a[rank]
        assert item["layer"] == 2 and item["qkv"] == src["qkv"]
        assert item["saved"] == src["saved"] and src["policy"] == "three"
        expected = src["measures"][name]
        assert item["flags"] == expected["flags"]
        assert all(math.isclose(expected[k], item[k], rel_tol=1e-9) for k in ("n2","d2","l2"))
        assert item["l2"] < 0.01
        keys = set(map(str, spans))
        assert set(item["times"]) == set(item["output"]) == keys
        assert set(item["output"].values()) == {expected["output"]}
        ids = item["rejects"]
        assert sorted(set(ids)) == ids
        assert all(0 <= i < 1024 for i in ids)
        assert len(ids) == expected["rejects"]
        times = item["times"]
        stats = {}
        for span in spans:
            if span in (24, 48):
                # Here span names the grid width. The sorted reject list
                # is partitioned round-robin, ignoring original tile spans.
                tasks = span
                bucket = Counter(i % tasks for i in range(len(ids)))
            else:
                tasks = 1024 // span
                bucket = Counter(i // span for i in ids)
            samples = times[str(span)]
            assert len(samples) == cfg["rounds"]
            assert all(0 < s < 1000 and math.isfinite(s) for s in samples)
            pairs = list(zip(times["32"], samples, strict=True))
            stats[str(span)] = dict(
                tasks=tasks, active_programs=len(bucket),
                most_in_one_program=max(bucket.values(),default=0),
                median=median(samples), ratio=median(times["32"]) / median(samples),
                saved=median(a - b for a, b in pairs),
                wins=sum(a > b for a, b in pairs),
            )
        rows.append(dict(rank=rank, name=name, rejects=len(ids), spans=stats))
    assert not required
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Leave checks enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--graph", type=Path)
    cli.add_argument("--panel", default="peak", choices=("peak","archive","articles","incident"))
    args = cli.parse_args()
    print(json.dumps(locate(), allow_nan=False))
    path = args.graph or REPORT / (args.panel + ".json")
    if args.graph or path.is_file():
        print(json.dumps(replay(load(path), args.panel), allow_nan=False))
