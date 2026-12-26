"""Audit a private workflow.py run in place. Prints aggregates, never prompts."""

import argparse
import json
import math
import statistics
from pathlib import Path

import audit_bundle as bundle
import receipt
import stage
from risk import FRONT


def resolve(root, name):
    special = {
        "capture": "capture-proof",
        "model": "fixed",
        "receipt": "fixed-receipt",
        "trace": "profile",
        "live-numerics": "live",
        "numerics": "numeric",
        "tail": "tail/op",
        "replay": "replay/op",
        "stress": "stress/stress",
        "causal": "causal/causal",
        "front-causal": "front-causal/causal",
        "counters": "counters/counters",
        "equiv": "equivalence/equivalence",
        "first-pair": "fixed/first-pair",
    }
    for board, code in (("live", "live"), ("replay", "numeric")):
        for key, case in (("base", "base"), ("squad", "squad96"), ("lookup", "lookup277")):
            special[board + "-" + key] = code + "-check-" + case + "/op"
    if name.startswith(("challenge-", "confirmation-")):
        return root / name / "op.json"
    return root / (special.get(name, name) + ".json")


def means(pairs):
    # Keep the on-server integrity check stdlib only. stage.py computes
    # intervals from the same pairs on the analysis host.
    rows = pairs["rows"]
    assert len(rows) == len({t["meta"]["input_hash"] for t in rows}) == 384
    times, hits = {}, {}
    for arm in stage.ARMS:
        data = [row["values"][arm] for row in rows]
        assert all(x["correct"] in (0, 1) for x in data)
        assert all(math.isfinite(x[k]) and x[k] > 0 for x in data for k in stage.TIMES)
        times[arm] = {k: statistics.mean(x[k] for x in data) for k in stage.TIMES}
        hits[arm] = sum(x["correct"] for x in data)
    return dict(
        n=len(rows),
        means=times,
        counts=hits,
        ratio={k: times["bf16"][k] / times["pv"][k] for k in stage.TIMES},
        delta_native=(hits["pv"] - hits["native"]) / len(rows),
    )


def match_receipts(fixed, natural):
    # Python builds case tuples. JSON decodes those tuples as lists.
    # Compare their fields recursively, including the exact replay binary.
    for k in (
        "pci",
        "proof",
        "scaffold",
        "policy",
        "image",
        "hits",
        "variant",
        "compile_flags",
        "op_source",
        "integration_source",
        "kernel_source",
        "chunk",
        "graph",
        "graph_replays",
    ):
        bundle.cross(fixed[k], natural[k], "fixed vs natural/" + k)


def inspect(root, level):
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    path = lambda n: resolve(root, n)
    read = lambda n: receipt.read(path(n))
    r = read("receipt")
    v = r["variant"]
    identity = (v, r["proof"]["binary"], r["proof"]["stage"])
    # Rebuild the receipt using the sources and libraries copied into each
    # isolated run. This check also supports uncommitted development builds.
    fresh = receipt.record(root / "build", root / "replay", root / "fixed")
    bundle.cross(fresh, r, "fixed proof")
    summary = dict(
        variant=v,
        compiler=r["compile_flags"],
        source=r["scaffold"],
        binary=identity[1],
        graph=r["graph"],
        replays=r["graph_replays"],
        hits=r["hits"],
    )
    assert all((read(k)["binary"], read(k)["stage"]) == identity[1:] for k in ("model", "trace"))
    summary["tail"] = bundle.read_op(path("tail"), (32768,), identity)[32768, "fp16"]
    summary["production"] = {
        str(k): a
        for (k, t), a in bundle.read_op(path("replay"), bundle.lengths(v), identity).items()
        if t == "bf16"
    }
    pair = read("model")
    summary["fixed"] = bundle.check_pair(pair, read("trace"), r)
    summary["paired_saving_ms"] = {k: statistics.median(x) for k, x in pair["paired_saving_ms"].items()}
    if v in FRONT:
        summary["first_increment_ms"] = bundle.first_pairs(read("first-pair"), r)
    if level == "pair":
        return summary
    bundle.checks(path, identity)
    groups = bundle.tensors(path, identity, r)
    groups["challenge"] = bundle.out_of_sample(path, identity)
    if path("confirmation").is_file():
        groups["confirmation"] = bundle.out_of_sample(path, identity, True)
    for key, g in groups.items():
        summary[key] = dict(
            count=g["count"],
            max_relative_l2={n: b["maximum"] for n, b in g["metrics"].items()},
            over_one_percent={n: b["over_budget"] for n, b in g["metrics"].items()},
        )
    if level == "tensors":
        return summary
    run = receipt.record(root / "build", root / "replay", root / "pv")
    bundle.cross(run, receipt.read(root / "natural-receipt.json"), "natural proof")
    match_receipts(r, run)
    paths = [root / a / "requests.json" for a in stage.ARMS]
    for folder in paths:
        arm = receipt.origin(folder.parent)
        assert arm["image"] == r["image"] and arm["pci"] == r["pci"]
    pairs = stage.pair(paths)
    bundle.cross(pairs, read("pairs"), "scoring pairs")
    summary["natural"] = means(pairs)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--level", choices=("pair", "tensors", "natural"), default="pair")
    args = p.parse_args()
    print(json.dumps(inspect(args.out.resolve(), args.level), indent=2, allow_nan=False))
