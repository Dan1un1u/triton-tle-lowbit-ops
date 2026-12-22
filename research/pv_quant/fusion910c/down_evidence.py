"""Recheck the repeated 32K Prefill inputs and isolated expert reduction tests."""

from hashlib import sha256
from pathlib import Path
import json
import argparse
from statistics import median

from quality_matrix import signature
from score import read, check_cfg
from timing import proof
from workload import PROMPTS
from route_patch import PINS


def core(path, board):
    doc = read(path)
    assert doc["completed"]
    model = check_cfg(doc, board)
    assert doc["workload"]["sha"] == PROMPTS["forward"] and not doc["samples"]
    assert not doc.get("free_output") and doc["host_modes"] == ["arg_cache"]
    result = dict(
        board=board,
        config=signature(doc),
        model=model,
        source=sha256(path.read_bytes()).hexdigest(),
    )
    return doc, result


def fingerprints(path, board):
    d, result = core(path, board)
    seen = {}
    records = d["probe"]
    assert len(records) == 6
    for item in records:
        mode = item["mode"]
        proof(item["row"], d["pv"], mode, item["row"]["output_token_sha256"])
        assert not item["row"]["fixed_decode_workers"]
        assert [w["rank"] for w in item["workers"]] == [0, 1]
    for mode in ("frozen", "guard"):
        group = [v for v in records if v["mode"] == mode]
        assert len(group) == 3
        summary = seen[mode] = dict(
            unique_responses=len({x["row"]["output_token_sha256"] for x in group}),
            ranks=[],
        )
        for rank in (0, 1):
            rows = [v["workers"][rank]["checks"] for v in group]
            output = {}
            for layer in ("0", "1", "2", "47"):
                x = [v[layer] for v in rows]
                fields = [
                    "kv",
                    "attention",
                    "routes",
                    "expert_input",
                    "folded",
                    "down_f32",
                    "down_bf16",
                ]
                output[layer] = dict(
                    distinct={k: len({json.dumps(z[k]) for z in x}) for k in fields}
                )
                if layer in ("0", "2"):
                    replays = [s for v in x for s in v["replays"]]
                    assert len(replays) == 6
                    output[layer]["replays"] = replays
            summary["ranks"].append(output)
    result.update(runs=seen)
    return result


def test(path, board):
    d, result = core(path, board)
    assert d["pv"]["ordered_probe"]["binaries"] == PINS
    sample = d["sample_request"]
    assert not sample["fixed_decode_workers"]
    proof(sample, d["pv"], "guard", sample["output_token_sha256"])
    ranks = d["down_measure"]
    assert [v["rank"] for v in ranks] == [0, 1]
    summaries = {}
    for r in ranks:
        assert [v["layer"] for v in r["details"]] == [0, 2, 20, 47]
        for layer in r["details"]:
            assert not layer["scaled_code_mismatch"]
            root = layer["arms"]
            assert set(root) == {"stock", "pair", "tree", "scaled"}
            for k, row in root.items():
                assert max(row["torch_l2"], row["vs_stock"]) < 0.01
                if k != "stock":
                    assert row["different_full_outputs"] == [0, 0]
                assert (
                    len(row["times_ms"]) == 24
                    and median(row["times_ms"]) == row["median_ms"]
                )
                summaries.setdefault(k, []).append(row)
    results = {}
    for k, rows in summaries.items():
        results[k] = dict(
            median_ms=median(r["median_ms"] for r in rows),
            worst_l2=max(r["torch_l2"] for r in rows),
            worst_vs_stock=max(r["vs_stock"] for r in rows),
            maximum_differences=max(max(r["different_full_outputs"]) for r in rows),
        )
    result.update(
        ranks=ranks,
        binaries=PINS,
        summary=results,
        implementation=d["pv"]["ordered_probe"],
    )
    return result


def bounds(path, board):
    doc, res = core(path, board)
    cfg = doc["pv"]
    assert cfg["ordered_probe"]["range_only"]
    assert cfg["ordered_probe"]["binaries"]["tree"] == PINS["tree"]
    proof(
        doc["sample_request"],
        cfg,
        "guard",
        doc["sample_request"]["output_token_sha256"],
    )
    rows = doc["down_measure"]
    assert [r["rank"] for r in rows] == [0, 1]
    layers = [x for row in rows for x in row["details"]]
    assert [x["layer"] for x in layers] == list(range(48)) * 2
    assert max(x["l2"] for x in layers) < 0.01
    upper = [x["above"] for x in layers]
    res.update(
        tree=PINS["tree"],
        layers=len(layers),
        maximum=max(x["peak"][-1] for x in layers),
        peak_percentiles=[max(x["peak"][i] for x in layers) for i in range(4)],
        tokens=len(layers) * 32768,
        layers_reaching={k: sum(a[k] > 0 for a in upper) for k in upper[0]},
        tokens_reaching={k: sum(a[k] for a in upper) for k in upper[0]},
        worst_l2=max(x["l2"] for x in layers),
    )
    return res


def audit(path, board):
    d = read(path)
    model = check_cfg(d, board)
    assert d["retrieval_completed"] and d["pv"]["reduction"]["audit"]
    request = d["retrieval"]
    assert 1 <= len(request) <= 216
    kind = d["pv"]["reduction"]["kind"]
    entries = []
    counts = {}
    for item in request:
        assert item["order"] == ["guard"] and item["guard"]["graph_replays"] == 127
        workers = item["reduction_workers"]
        assert len(workers) == 2
        for rank, worker in enumerate(workers):
            assert rank == worker["rank"]
            entries.extend(worker["checks"])
        key = item["input_token_sha256"]
        counts.setdefault(key, set()).add(item["guard"]["output_token_sha256"])
    assert len(entries) == 96 * len(request)
    return dict(
        board=board,
        model=model,
        config=signature(d),
        kind=kind,
        source=sha256(path.read_bytes()).hexdigest(),
        pilot=d["pv"]["reduction"]["pilot"],
        digest=PINS[kind],
        runs=len(request),
        prompts=len(counts),
        requests_with_variation=sum(len(x) > 1 for x in counts.values()),
        highest_contribution=max(v["highest"] for v in entries),
        max_torch_l2=max(v["torch_l2"] for v in entries),
        max_tree_l2=max(v["vs_fp32_tree"] for v in entries),
        checked_full_repeats=len(entries),
        scored_elements=sum(v["rows"] for v in entries) * 2048,
        torch_differences=sum(v["changed_vs_reference"] for v in entries),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["layers", "probe", "audit", "range"])
    cli.add_argument("--board", type=int, required=True)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--save", type=Path, required=True)
    opts = cli.parse_args()
    result = dict(layers=fingerprints, probe=test, audit=audit, range=bounds)[
        opts.mode
    ](opts.input, opts.board)
    opts.save.write_text(
        json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
