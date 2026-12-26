"""Paired AB/BA, same engine, GPU, graph and inputs. Fixed tokens, no assessment of accuracy."""

import json
import math
import statistics
from pathlib import Path

TRAJECTORY = "cf938f7a6e21ea9b54173c7f8e14f031d94f983f5c931e7dd4364ec466bc045e"
TIMES = ("prefill_s", "decode_s", "wall_s")


def ci(values):
    """Exact distribution-free median interval using paired sign counts."""
    x = sorted(values)
    n = len(x)
    tails = 0
    for i in range(n):
        tails += math.comb(n, i)
        if 40 * tails > 2**n:
            return [x[i], x[n - 1 - i]]
    raise AssertionError


def analyze(d):
    assert __debug__ and d["complete"] and d["graph_mode"] == "FULL_DECODE_ONLY"
    assert (d["n_in"], d["chunk"], d["n_out"]) == (32768, 8192, 128) and d[
        "forced_trajectory"
    ] == TRAJECTORY
    assert all(len(d[k]) == 64 for k in ("binary", "proof", "stage"))
    ids = d["ids"]
    rounds = d["rounds"]
    assert len(set(ids)) == len(ids) == 2 and rounds >= 6 and rounds % 2 == 0
    assert d["policies"] == {str(v): f"P127-{v}-8192-16384-24576-32768-tail256" for v in ids}
    rows = d["samples"]
    assert len(rows) == 2 * rounds
    groups = [[], []]
    for j, row in enumerate(rows):
        i = j // 2
        arm = (j % 2) ^ (i % 2)
        p = row["pv"]
        assert row["round"] == i and row["variant"] == p["variant"] == ids[arm]
        assert row["graph_replays"] == 127 and p["calls"] == 192 and p["fit_layers"] == 48
        assert p["by_keys"] == dict.fromkeys(["8192", "16384", "24576", "32768"], 48)
        assert all(math.isfinite(row[k]) and row[k] > 0 for k in TIMES)
        assert row["wall_s"] >= max(row["prefill_s"], row["decode_s"])
        groups[arm].append(row)
    result = {}
    for name in TIMES:
        a, b = ([1000 * t[name] for t in g] for g in groups)
        signed = [x - y for x, y in zip(a, b, strict=True)]
        result[name] = dict(
            median_ms=list(map(statistics.median, [a, b])),
            saved_ms=statistics.median(signed),
            ci95_ms=ci(signed),
            ab_ms=statistics.median(signed[::2]),
            ba_ms=statistics.median(signed[1::2]),
            wins=sum(v > 0 for v in signed),
        )
    return result


if __name__ == "__main__":
    import argparse
    import hashlib

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("proof", type=Path)
    args = p.parse_args()
    data = json.loads(args.records.read_bytes())
    proof = json.loads(args.proof.read_bytes())
    assert proof["verified"] and hashlib.sha256(args.proof.read_bytes()).hexdigest() == data["proof"]
    assert all(data[k] == proof[k] for k in ("binary", "stage"))
    for v in data["ids"]:
        assert {
            (t["keys"], t["dtype"])
            for t in proof["tests"]
            if t["layer"] == 47 and t["tail"] == 256 and t["accuracy"][str(v)]["same_l2"] < 0.01
        } == {(n, s) for n in (8192, 16384, 24576, 32768) for s in ("fp16", "bf16")}
    assert analyze(data) == data["summary"]
    print(json.dumps(data["summary"], indent=2, allow_nan=False))
