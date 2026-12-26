"""Post-run diagnostic of local guard activation on complete, paired natural requests."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import stage

CHUNKS = (8192, 16384, 24576, 32768)
FIELDS = (
    "shard",
    "index",
    "heads_8",
    "heads_16",
    "heads_24",
    "heads_32",
    "extra_key_groups",
    "repair_waves",
)


def collect(source):
    # No model calls, token content, answers, activations or host paths.
    blob = source.read_bytes()
    p = json.loads(blob)
    stage.verify(p)
    assert p["arm"] == "pv" and len(p["samples"]) == 384 and p["shards"] == list(range(6))
    rows = []
    for a in p["samples"]:
        v = a["audit"]["pv"]
        hits = v["shifted_heads"]
        rows.append(
            [
                a["shard"],
                a["index"],
                *(hits.get(str(n), 0) for n in CHUNKS),
                v["shifted_tiles"],
                v["rescue_waves"],
            ]
        )
    return dict(
        sha256=hashlib.sha256(blob).hexdigest(),
        variant=p["variant"],
        binary=p["binary"],
        fields=list(FIELDS),
        events=rows,
    )


def summary(vec):
    z = sorted(vec)
    assert len(z) > 0 and all(math.isfinite(n) for n in z)

    def quantile(q):
        pos = (len(z) - 1) * q
        lo = math.floor(pos)
        return z[lo] + (z[math.ceil(pos)] - z[lo]) * (pos - lo)

    return dict(
        n=len(z),
        mean=statistics.mean(z),
        p50=quantile(0.5),
        p95=quantile(0.95),
        maximum=z[-1],
        minimum=z[0],
    )


def analyze(data, events):
    """Use the exact stage hashes to join timings. Descriptive, not causal."""
    proof = next(p for p in data["receipts"] if p["arm"] == "pv")
    assert proof["trace_digest"] == events["sha256"] and proof["binary"] == events["binary"]
    assert proof["policy"].startswith("P127-" + str(events["variant"]) + "-")
    assert events["fields"] == list(FIELDS)
    rows = events["events"]
    assert len(rows) == len(data["rows"]) == 384
    keys = set()
    elapsed = []
    for r, v in zip(rows, data["rows"], strict=True):
        key = tuple(r[:2])
        assert key == (v["meta"]["shard"], v["meta"]["index"]) and key not in keys
        keys.add(key)
        assert len(r) == 8 and all(type(i) == int and i >= 0 for i in r)
        assert all(h <= len(proof["coverage"][str(n)]) * 4 for n, h in zip(CHUNKS, r[2:6]))
        assert sum(r[2:6]) <= r[6] <= 64 * sum(r[2:6])
        a = v["values"]
        assert r[7] == a["pv"]["rescued_waves"]
        p = a["pv"]["prefill_s"]
        elapsed.append([p * 1000, (a["frozen"]["prefill_s"] - p) * 1000])
    assert sum(sum(r[2:6]) for r in rows) == proof["shifted_heads"]
    assert sum(r[6] for r in rows) == proof["shifted_tiles"]
    assert sum(r[7] for r in rows) == proof["rescued_waves"]

    def times(indices):
        return dict(
            prefill_ms=summary([elapsed[i][0] for i in indices]),
            saved_prefill_ms=summary([elapsed[i][1] for i in indices]),
        )

    ordered = sorted(range(384), key=lambda i: rows[i][6])
    out = dict(
        variant=events["variant"],
        board=proof["board"],
        expanded_by_chunk={str(n): summary([r[2 + i] for r in rows]) for i, n in enumerate(CHUNKS)},
        affected=sum(r[6] > 0 for r in rows),
        key_groups=summary([r[6] for r in rows]),
        repaired=sum(r[7] > 0 for r in rows),
        repair_waves=summary([r[7] for r in rows]),
        whole=times(ordered),
        saved_prefill_wins=sum(t[1] > 0 for t in elapsed),
    )
    if rows[ordered[95]][6] < rows[ordered[-96]][6]:
        out["outer_quartiles"] = [
            dict(groups=summary([rows[i][6] for i in subset]), **times(subset))
            for subset in (ordered[:96], ordered[-96:])
        ]
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("pairs", type=Path)
    a.add_argument("events", type=Path)
    a.add_argument("--collect", type=Path, help="Complete requests.json of the PV arm, on the device host")
    args = a.parse_args()
    if not __debug__:
        raise RuntimeError("Run checks without -O")
    raw = collect(args.collect) if args.collect else json.loads(args.events.read_bytes())
    report = analyze(json.loads(args.pairs.read_bytes()), raw)
    if args.collect:
        with args.events.open("x", encoding="utf-8") as f:
            f.write(json.dumps(raw, allow_nan=False, separators=(",", ":")) + "\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
