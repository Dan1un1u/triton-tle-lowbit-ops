"""Audit live, untimed PyTorch checks, including all shifted and repaired calls.

The result contains input/output hashes and distances only. No hidden-state
data is exported. Each operator comparison covers the entire output tensor.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "evidence"
SIZES = (8192, 16384, 24576, 32768)
MANDATORY = {(n, l) for n in SIZES for l in (0, 45)} | {(8192, 21)}
METRICS = ("same_l2", "pv_only_l2", "algorithm_l2", "actual_l2")
ITEMS = ("keys", "layer", "waves", "repairs", "shifts", *METRICS)
SAMPLES = ("shard", "index", "domain", "input_hash", "output_hash", "calls", "graphs", "forced", "waves")


def read(p):
    return json.loads(p.read_bytes())


def pack(files, grid=False, recover=False, variant=1099):
    assert variant == 1099 or (grid and variant in range(1111, 1117))
    parts = []
    for source in files:
        doc = read(source)
        assert doc["arm"] == (f"{variant}_live_grid" if grid else "1017_live_check")
        assert doc["natural"] and (doc["complete"] or grid and recover)
        assert doc["variant"] == (variant if grid else 1017) and doc["sampling"] == [0, 0, 128, True]
        assert doc["graph_mode"] == "FULL_DECODE_ONLY" and doc["pages"] == 520
        assert (doc["input_tokens"], doc["chunk"], doc["output_tokens"]) == (32768, 8192, 128)
        assert len(doc["warmup"]) == 1 and doc["dispatch"]["visible_devices"] == 1
        assert all(
            doc["capture"][k] == 48 for k in ("matrix_key_decode", "matrix_value_decode", "packed_k_decode")
        )
        for n in SIZES:
            assert doc["coverage"][str(n)] == {str(l): 256 for l in range(48)}
        part = {k: doc[k] for k in ("source", "stage", "binary", "probe", "shards", "case_set", "limit")}
        part.update(
            digest=hashlib.sha256(source.read_bytes()).hexdigest(),
            board=doc["dispatch"]["pci_bus_id"],
            requests=[],
        )
        if grid:
            test = doc["tested"]
            assert int(test["pci"][5:7], 16) == part["board"]
            assert len(doc["shards"]) == 1 and 0 <= doc["start"] < doc["end"] <= 64
            assert part["binary"] == test["proof"]["binary"] and part["stage"] == test["proof"]["stage"]
            assert 0 < len(doc["samples"]) <= doc["end"] - doc["start"]
            assert not doc["complete"] or len(doc["samples"]) == doc["end"] - doc["start"]
            part.update(
                **({"variant": variant} if variant != 1099 else {}),
                image=test["image"],
                op=test["proof"]["sha256"],
                start=doc["start"],
                end=doc["end"],
                finished=doc["complete"],
            )
        for v in doc["samples"]:
            checked = v["checked"]
            assert all(row["elements"] == 33554432 for row in checked)
            row = {k: v[k] for k in SAMPLES}
            row["heads"] = [v["shifts"].get(str(n), 0) for n in SIZES]
            row["measurements"] = [[r[k] for k in ITEMS] for r in checked]
            if "tiles" in v:
                row["tiles"] = v["tiles"]
                row["cuts"] = [[m["keys"], m["layer"], m["cuts"]] for m in checked if m["cuts"]]
            part["requests"].append(row)
        parts.append(part)
    return dict(fields=list(ITEMS), parts=parts)


def validate(row, grid=False):
    assert row["calls"] == 192 and row["graphs"] == 127 and row["forced"] == 0
    runs = {}
    for z in row["measurements"]:
        m = dict(zip(ITEMS, z, strict=True))
        key = (m["keys"], m["layer"])
        assert m["keys"] in SIZES and m["layer"] in range(48) and key not in runs
        assert 0 <= m["waves"] <= m["repairs"] <= m["waves"] * 4
        assert m["shifts"] in range(5)
        assert grid or key in MANDATORY or m["shifts"] or m["waves"]
        assert all(math.isfinite(m[k]) and m[k] >= 0 for k in METRICS)
        runs[key] = m
    if grid:
        assert list(runs) == [(n, l) for n in SIZES for l in range(48)]
    assert MANDATORY <= runs.keys()
    assert row["waves"] == sum(m["waves"] for m in runs.values())
    assert row["heads"] == [sum(m["shifts"] for m in runs.values() if m["keys"] == n) for n in SIZES]
    return runs


def eligible(n, cut=65536):
    """Query/key interactions using int8 PV per Q head, before emergency repair.

    The causal diagonal itself is a triangle of valid interactions. Inner groups
    are always entirely visible. Count neither padded slots nor diagonal zeros.
    """
    assert n in SIZES and cut % 128 == 0
    return sum(
        max(0, min(n - 8192 + q + 128 - 256, cut) - 256) * 128
        for q in range(2048 if n == 8192 else 0, 8192, 128)
    )


def coverage(data, grid=False):
    per_head = 48 * 4 * 8
    work = Counter()
    for row in data:
        runs = validate(row, grid=grid)
        cuts = {(n, l): a for n, l, a in row["cuts"]}
        assert len(cuts) == len(row["cuts"])
        assert {pos: r["shifts"] for pos, r in runs.items() if r["shifts"]} == {
            p: len(a) for p, a in cuts.items()
        }
        tiles = 0
        for (n, _), starts in cuts.items():
            for j in starts:
                assert n - 8192 + (2048 if n == 8192 else 0) <= 128 * j < n - 256
                tiles += (n - 256) // 128 - j
                work[n] += 8 * (eligible(n) - eligible(n, 128 * j))
        assert tiles == row["tiles"]
    result = {}
    for n in SIZES:
        scale = len(data) * per_head
        pairs = (n - 8192) * 8192 + 8192 * 8193 // 2
        m = eligible(n)
        assert m <= pairs
        total = scale * pairs
        planned = m * scale - work[n]
        assert 0 <= planned <= total
        result[str(n)] = dict(
            visible=total, integer=planned, integer_share=planned / total, unexpanded_share=m / pairs
        )
    total = sum(m["visible"] for m in result.values())
    integer = sum(m["integer"] for m in result.values())
    result["total"] = dict(visible=total, integer=integer, integer_share=integer / total)
    return result


def stats(data):
    def summary(k):
        order = sorted(data, key=lambda x: x[k])
        worst = order[-1]
        return dict(
            p50=order[(len(order) - 1) // 2][k],
            p95=order[math.ceil(len(order) * 0.95) - 1][k],
            p99=order[math.ceil(len(order) * 0.99) - 1][k],
            maximum=worst[k],
            exceed=sum(x[k] >= 0.01 for x in data),
            where=[worst[j] for j in ("shard", "index", "layer", "keys")],
        )

    return dict(count=len(data), **{k: summary(k) for k in METRICS})


def analyze(payload, panel, guards, partial=False):
    assert payload["fields"] == list(ITEMS) and payload["parts"]
    proof = next(r for r in panel["receipts"] if r["arm"] == "pv")
    assert proof["policy"].startswith("P127-1017-") and proof["binary"] == guards["binary"]
    assert proof["trace_digest"] == guards["sha256"]
    scored = {(r["meta"]["shard"], r["meta"]["index"]): r for r in panel["rows"]}
    events = {(r[0], r[1]): r for r in guards["events"]}
    assert len(scored) == len(events) == 384
    seen = set()
    seen_hashes = set()
    outputs = guards_same = waves = nshift = nrepaired = 0
    boards = Counter()
    counts = Counter()
    groups = defaultdict(list)
    accounting = []
    for part in payload["parts"]:
        assert (
            part["binary"] == proof["binary"]
            and part["stage"] == proof["stage"]
            and part["case_set"] == proof["cases"]
        )
        assert part["probe"] == payload["parts"][0]["probe"]
        assert part["source"] == read(ROOT / "b74g-release.json")["source"]
        if not partial:
            assert part["limit"] == 0 and len(part["requests"]) == 64 * len(part["shards"])
        for row in part["requests"]:
            key = row["shard"], row["index"]
            assert key[0] in part["shards"] and key not in seen and row["input_hash"] not in seen_hashes
            seen.add(key)
            seen_hashes.add(row["input_hash"])
            assert all(row[k] == scored[key]["meta"][k] for k in ("input_hash", "domain"))
            outputs += int(row["output_hash"] == scored[key]["values"]["pv"]["output_hash"])
            if "tiles" in row:
                accounting.append(row)
            guards_same += int(
                row["heads"] == events[key][2:6]
                and row["waves"] == events[key][7]
                and row.get("tiles", events[key][6]) == events[key][6]
            )
            boards[part["board"]] += 1
            counts[row["domain"]] += 1
            waves += row["waves"]
            nshift += int(any(row["heads"]))
            nrepaired += int(row["waves"] > 0)
            for (n, l), m in validate(row).items():
                el = dict(shard=key[0], index=key[1], **m)
                groups["all"].append(el)
                groups["fixed" if (n, l) in MANDATORY else "additional"].append(el)
                if (n, l) in MANDATORY:
                    groups[f"L{l}-{n // 1024}K"].append(el)
                if m["shifts"]:
                    groups["shifted"].append(el)
                if m["waves"]:
                    groups["repaired"].append(el)
    if not partial:
        assert seen == scored.keys()
        assert counts == dict(hotpot=192, squad=96, lookup=96)
    return dict(
        prompts=len(seen),
        boards=dict(boards),
        output_matches=outputs,
        guard_matches=guards_same,
        expanded=nshift,
        repaired=nrepaired,
        repair_waves=waves,
        domains=dict(counts),
        visible_pv=coverage(accounting) if len(accounting) == len(seen) else None,
        metrics={k: stats(v) for k, v in groups.items()},
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", type=Path)
    p.add_argument("--from-raw", type=Path, nargs="+")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--panel", default="natural-1017")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    x = pack(args.from_raw) if args.from_raw else read(args.record)
    report = analyze(
        x,
        read(ROOT / (args.panel + "-pairs.json")),
        read(ROOT / (args.panel + "-guards.json")),
        args.partial,
    )
    if args.from_raw:
        with args.record.open("x", encoding="utf-8") as f:
            json.dump(x, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
    print(json.dumps(report, indent=2))
    if report["metrics"]["all"]["same_l2"]["exceed"]:
        raise SystemExit("Found live outputs outside the implementation budget")


if __name__ == "__main__":
    main()
