"""Audit the full 384 x 4 x 48 live grid, with complete output tensors.

Start with --partial for individual index ranges. Final review also checks
the timed 1099 trajectories and compares overlapping 1017 PyTorch probes.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from sensitive_check import (
    ITEMS,
    METRICS,
    ROOT,
    coverage,
    pack,
    read,
    stats,
    validate,
)


def load_many(files):
    parts = []
    for path in files:
        payload = read(path)
        assert payload["fields"] == list(ITEMS)
        parts.extend(payload["parts"])
    return dict(fields=list(ITEMS), parts=parts)


def overlap(history, grid_rows):
    assert history["fields"] == list(ITEMS)
    observed = set()
    covered = 0
    tag_matches = 0
    panel_matches = 0
    metric_deltas = {k: 0.0 for k in METRICS}
    for part in history["parts"]:
        for x in part["requests"]:
            key = x["shard"], x["index"]
            assert key in grid_rows and key not in observed
            observed.add(key)
            r = grid_rows[key]
            assert x["input_hash"] == r["input_hash"]
            panel_matches += int(x["output_hash"] == r["output_hash"])
            tag_matches += int(all(x[k] == r[k] for k in ("heads", "tiles", "cuts", "waves")))
            full = validate(r, grid=True)
            for pos, old in validate(x).items():
                covered += 1
                for k in METRICS:
                    metric_deltas[k] = max(metric_deltas[k], abs(full[pos][k] - old[k]))
    assert observed == grid_rows.keys()
    return dict(
        tensors=covered,
        max_absolute_metric_delta=metric_deltas,
        output_matches=panel_matches,
        guard_matches=tag_matches,
    )


def analyze(payload, partial=False, peer_only=False, history=None, variant=1099):
    assert payload["fields"] == list(ITEMS) and payload["parts"]
    family = 80 if variant == 1099 else (82 if variant >= 1117 else 81)
    tag = f"b{family}h"
    if variant != 1099 and peer_only:
        pin = read(ROOT / f"b{family}-design.json")
        assert variant in pin["arms"]
    else:
        pin = read(ROOT / f"{tag}-release.json")
        assert variant == pin["variant"]
    assert history is None or variant == 1099
    panel_name = "natural-1017" if peer_only else f"natural-{variant}"
    p = read(ROOT / f"{panel_name}-pairs.json")
    g = read(ROOT / f"{panel_name}-guards.json")
    proof = next(m for m in p["receipts"] if m["arm"] == "pv")
    assert g["sha256"] == proof["trace_digest"] and g["binary"] == proof["binary"]
    assert partial or not peer_only
    baseline = read(ROOT / "b74g-receipt.json")
    if not peer_only:
        receipt = read(ROOT / f"{tag}-receipt.json")
        assert proof["policy"].startswith(f"P127-{variant}-") and g["variant"] == variant
        assert proof["binary"] == pin["binary"] == receipt["proof"]["binary"]
        assert proof["stage"] == receipt["proof"]["stage"]
    panel = {(m["meta"]["shard"], m["meta"]["index"]): m for m in p["rows"]}
    events = {tuple(f[:2]): f[2:] for f in g["events"]}
    assert len(panel) == 384 and panel.keys() == events.keys()
    grid = {}
    seen = set()
    boards = Counter()
    domains = Counter()
    groups = defaultdict(list)
    forced = graphs = out_matches = guard_matches = waves = 0
    by_layer = defaultdict(list)
    for part in payload["parts"]:
        assert part.get("variant", 1099) == variant
        assert part["binary"] == pin["binary"] and part["source"] == pin["source"]
        assert part["stage"] == payload["parts"][0]["stage"]
        assert part["probe"] == payload["parts"][0]["probe"]
        assert part["case_set"] == proof["cases"] and part["image"] == baseline["image"]
        if not peer_only:
            assert part["stage"] == proof["stage"]
        assert set(part["probe"]) == {"sensitive.py", "runner.py", "grid.py", "repair_math.py"}
        assert len(part["shards"]) == 1 and part["limit"] == 0
        assert 0 <= part["start"] < part["end"] <= 64
        assert 0 < len(part["requests"]) <= part["end"] - part["start"]
        assert not part["finished"] or len(part["requests"]) == part["end"] - part["start"]
        for j, r in enumerate(part["requests"]):
            key = r["shard"], r["index"]
            assert key == (part["shards"][0], part["start"] + j)
            assert key not in grid and key in panel and r["input_hash"] not in seen
            assert all(r[k] == panel[key]["meta"][k] for k in ("input_hash", "domain"))
            grid[key] = r
            seen.add(r["input_hash"])
            boards[part["board"]] += 1
            domains[r["domain"]] += 1
            forced += r["forced"]
            graphs += r["graphs"]
            waves += r["waves"]
            out_matches += int(r["output_hash"] == panel[key]["values"]["pv"]["output_hash"])
            guard_matches += int([*r["heads"], r["tiles"], r["waves"]] == events[key])
            for (n, layer), m in validate(r, grid=True).items():
                z = dict(shard=key[0], index=key[1], **m)
                for bucket in ["all", r["domain"], f"kv{n}", "shifted" if m["shifts"] else "regular"]:
                    groups[bucket].append(z)
                if m["waves"]:
                    groups["repaired"].append(z)
                by_layer[layer].append(z)
    assert len(groups["all"]) == len(grid) * 192
    if not partial:
        assert grid.keys() == panel.keys() and len(seen) == 384
        assert domains == dict(hotpot=192, squad=96, lookup=96)
        assert all(len(by_layer[l]) == 384 * 4 for l in range(48))
    if not peer_only:
        assert out_matches == guard_matches == len(grid), "Score run and live observations disagree"
    totals = {k: stats(rows) for k, rows in groups.items()}
    for k in METRICS:
        totals["all"][k]["prompts_exceeding"] = len(
            {(z["shard"], z["index"]) for z in groups["all"] if z[k] >= 0.01}
        )
    return dict(
        prompts=len(grid),
        tensors=len(groups["all"]),
        elements=len(groups["all"]) * 8192 * 32 * 128,
        boards=dict(boards),
        domains=dict(domains),
        forced_tokens=forced,
        decode_graphs=graphs,
        peer_only=peer_only,
        output_matches=out_matches,
        protection_matches=guard_matches,
        repair_waves=waves,
        visible_pv=coverage(list(grid.values()), grid=True),
        metrics=totals,
        per_layer={str(l): stats(rows) for l, rows in sorted(by_layer.items())},
        overlap_1017=overlap(history, grid) if history else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", nargs="+", type=Path, help="Sanitized JSON file(s)")
    p.add_argument("--from-raw", type=Path, nargs="+", help="Create a new sanitized JSON file")
    p.add_argument("--recover", action="store_true", help="Allow complete requests from an interrupted run")
    p.add_argument("--partial", action="store_true")
    p.add_argument(
        "--peer-only",
        action="store_true",
        help="Use 1017 input identities before the 1099 panel is available",
    )
    p.add_argument("--variant", type=int, choices=(1099, *range(1111, 1125)), default=1099)
    p.add_argument("--history", type=Path, help="Optional 1017 sensitive measurement file")
    p.add_argument("--summary", type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if args.from_raw:
        assert len(args.records) == 1
        data = pack(args.from_raw, grid=True, recover=args.recover, variant=args.variant)
    else:
        data = load_many(args.records)
    report = analyze(
        data,
        args.partial,
        args.peer_only,
        read(args.history) if args.history else None,
        variant=args.variant,
    )
    if args.from_raw:
        with args.records[0].open("x", encoding="utf8") as f:
            json.dump(data, f, allow_nan=False, separators=(",", ":"))
            f.write("\n")
    if args.summary:
        with args.summary.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("metrics", "per_layer")}, indent=2))
    print(json.dumps(report["metrics"]["all"], indent=2))
    if report["metrics"]["all"]["same_l2"]["exceed"]:
        raise SystemExit("At least one complete output is outside the implementation budget")


if __name__ == "__main__":
    main()
