"""Link naturally generated timing outputs to their separately scored 32K questions.

Never score time-trial rows using targets from another prompt. Only aggregate
results and experiment digests are returned. No token ids or texts are exported.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from bridge import BOUND, BOUND9, check_report, tag
from campaign import parts
from policy_repeat import check_answers
from quality_check import check_matrix, MAIN
from quality_matrix import analyze, by_source, collect, squad_clusters
from score import check_cfg, pointer, read
from workload import DIRECTIONS, FOLLOWUP, SETS, ordered
from workload_audit import check_run


def compare_ids(qa, times, keys):
    assert set(times) == set(DIRECTIONS)
    assert len(keys) == len(set(keys)) and all(
        set(t) == set(keys) for t in times.values()
    )
    out = {}
    for task in SETS:
        batch = [key for key in keys if key[0] == task]
        local = out[task] = dict(n=len(batch))
        assert all(k in qa for k in batch)
        for label in DIRECTIONS:
            local[label] = sum(qa[k] == times[label][k] for k in batch)
        local["both"] = sum(
            qa[k] == times["forward"][k] == times["reverse"][k] for k in batch
        )
    return out


def audit(args):
    report = read(args.timing)
    board = report["board"]
    assert report["prompts"] == FOLLOWUP and report["per_task"] == 64
    label = args.label
    expected = {"bound": BOUND, "bound9": BOUND9}[label]
    groups, cfg, _, refs = collect(args.questions, board, [label], list(SETS))
    spec = report["arms"]["bound"]
    assert spec["config"] == cfg[label] and tag(spec["config"]) == expected
    sources = dict(report["sources"])
    for ds in SETS:
        assert sources["n-" + ds] == refs["n-" + ds]
    graded = {}
    for ds, index, requested in parts():
        name = f"{label}-{ds}{index}"
        path = pointer(args.questions, name)
        assert sha256(path.read_bytes()).hexdigest() == refs[name]
        doc = read(path)
        assert check_cfg(doc, board) == report["model"]
        check_answers(doc, requested)
        check_report(doc)
        for trial in doc["retrieval"]:
            key = (ds, trial["input_token_sha256"])
            assert key not in graded
            item = trial["guard"]
            assert item["graph_replays"] == 127 and item["calls"] == [144, 144]
            assert len(bytes.fromhex(item["output_token_sha256"])) == 32
            graded[key] = item["output_token_sha256"]
    assert len(graded) == sum(MAIN.values())
    universe = {ds: g["native"] for ds, g in groups.items()}
    keys = ordered(universe, "forward", True)
    assert set(keys).isdisjoint(ordered(universe, "forward", False))
    observed = {}
    for direction in DIRECTIONS:
        run_tag = spec["loads"][direction]["label"]
        path = pointer(args.output, run_tag)
        assert sha256(path.read_bytes()).hexdigest() == sources[run_tag]
        run = read(path)
        order, _, policy, route = check_run(run, board, universe, "bound", large=True)
        assert direction == order and cfg[label] == policy and route == spec["layers"]
        observed[direction] = {
            (x["task"], x["input_sha"]): x["metrics"]["output_token_sha256"]
            for x in run["multi"]
        }
    counts = compare_ids(graded, observed, keys)
    subset = {
        ds: {k: {h: row[h] for d, h in keys if d == ds} for k, row in ds_rows.items()}
        for ds, ds_rows in groups.items()
    }
    comparisons = [(label, "native")]
    summary = analyze(subset, comparisons)
    summary["by_source"] = by_source(
        subset, comparisons, squad_clusters(args.questions)
    )
    check_matrix(summary, dict.fromkeys(SETS, 64))
    summary.update(
        board=board,
        policy=expected,
        answers=counts,
        same_both=sum(v["both"] for v in counts.values()),
        timing=sources,
        scored=refs,
        prompts=FOLLOWUP,
    )
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("--label", choices=("bound", "bound9"), default="bound")
    p.add_argument("--timing", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--questions", required=True, type=Path)
    p.add_argument("--save", required=True, type=Path)
    a = p.parse_args()
    summary = audit(a)
    with a.save.open("x") as f:
        json.dump(summary, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(
        "Same 128 tokens in the graded run and both timed runs:",
        summary["same_both"],
        "of 256",
    )
