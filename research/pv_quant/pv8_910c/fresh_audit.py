"""Check prospective W8A8 question pairs, static K/V, graph replays, and PV error.

The original corpus may share articles and filler. Check question membership,
shape, order, and the complete prompt hash before using an answer in a pair.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

import calibrated_audit as panel
import fresh_inputs as inputs
import native_audit as native
import stage_fresh
import static_audit
import w8_compare

ROOT = panel.BASE / "diagnostics" / "fresh"
MANIFEST = "f31fb37af48c505bb51f086097686d5f8476fac662d4acad3acd209939ae67c8"
ARMS = ("native", "c8", "pv")
SETS = ("squad", "hotpot")
COUNTS = (1204, 7405)


def manifest(path):
    assert panel.digest(path) == MANIFEST
    data = panel.read(path)
    assert data["sampling"] == inputs.RULE and data["previous"] == inputs.FIRST
    assert data["builder_sha256"] == panel.digest(Path(inputs.__file__))
    assert inputs.BUILDER == panel.digest(Path(inputs.base.__file__))
    assert data["tokenizer_sha256"] == inputs.TOKENIZER and data["total"] == 1024
    assert data["version"] == inputs.base.VERSION and data["assets"] == inputs.base.PINS
    assert data["data_sha256"] == inputs.base.DATA and data["template_sha256"] == inputs.base.TEMPLATE
    groups = data["selection"]
    assert set(groups) == set(SETS)
    assert len(data["batches"]) == 16
    for i, b in enumerate(data["batches"]):
        assert b["file"] == f"block{i:02}.json" and b["count"] == 64
    all_ids = set()
    for j, name in enumerate(SETS):
        g = groups[name]
        assert g["candidates"] == COUNTS[j] and g["duplicate_texts_skipped"] == 0
        assert len(g["items"]) == 512 and len({x[1] for x in g["items"]}) == (35, 512)[j]
        for item, group in g["items"]:
            assert len(item) == 20 and item not in all_ids and len(group) == 16
            all_ids.add(item)
    return data


def disjoint(plan, previous):
    # The earlier set was scored with the same identity convention.
    prior = native.read(previous)
    assert prior["mode"] == "short" and len(prior["matches"]) == 1024
    assert [native.key(f) for f in prior["matches"]] == [
        (f"block{i:02}.json", j) for i in range(16) for j in range(64)
    ]
    ids = [f["item"] for f in prior["matches"]]
    assert len(set(ids)) == 1024
    for j, name in enumerate(SETS):
        info = plan["selection"][name]
        assert inputs.base.key("roster", ids[j * 512:(j+1) * 512]) == info["original"]
        assert set(ids).isdisjoint(item for item, _ in info["items"])


def install(raw, path):
    assert not raw["completed"] and raw["shadow_only"]
    assert raw["host_modes"] == ["arg_cache"] and raw["prefill_swiglu_arms"] == ["pipe8"]
    assert not raw["warmups"] and not raw["samples"] and not raw["pv"]["capture"]
    workers = sorted(raw["arg_reference"], key=lambda r:r["rank"])
    shadows = sorted(raw["pv_shadow"], key=lambda r:r["rank"])
    assert [w["rank"] for w in workers] == [w["rank"] for w in shadows] == [0, 1]
    assert all(w["verified_layers"] == 127 * 48 and w["graph_fallbacks"] == {} for w in workers)
    assert all(w["mode"] == "shadow" for w in shadows)
    return dict(
        sha=panel.digest(path), before=raw["kv_install"], after=raw["kv_after"],
        details=raw["pv"]["fixed_kv"], physical=[raw["physical_board"], *raw["physical_devices"]],
        replays=[w["graph_calls"] for w in workers], shadow=[len(w["checks"]) for w in shadows],
        peak=max(v["l2"] for w in shadows for v in w["checks"]),
    )


def ref_doc(path, plan, start):
    assert start in (0, 8)
    original = native.read(path)
    native.check_work(original, "short")
    assert original["batches"] == plan["batches"][start:start+8]
    record = {k: original[k] for k in (
        "identity", "config", "board", "trajectory_sha256", "samples", "batches"
    )}
    record["source"] = panel.digest(path)
    record["start"] = start
    return original, record


def order(i):
    return ["frozen", "int8"][::1-2*((i//4+i)%2)]


def collect(index, plan, path, baseline):
    assert 0 <= index < 16
    raw = panel.read(path)
    spec = plan["batches"][index]
    panel.qa.selected(raw, spec, panel.INFO, stage_fresh.ADAPTER, panel.PLAN)
    assert raw["config"]["input_tokens"] == 32768
    reference = [a for a in baseline["tasks"] if a["block"] == spec["file"]]
    assert len(reference) == 64
    rows = []
    for j, (task, ref) in enumerate(zip(raw["tasks"], reference, strict=True)):
        panel.check_input(task, ref, "short", j)
        assert task["suite"] == 0 and task["order"] == order(j)
        assert task["frozen"]["hits"] == [0, 0] and task["int8"]["hits"] == [144, 144]
        arms = dict(native=ref, c8=task["frozen"], pv=task["int8"])
        row = {
            "item": native.item_id(task, "short"), "domain": task["kind"],
            "cluster": task["length_bin"][:16], "order": task["order"],
            "scores": {a: panel.respond(w, "short") for a, w in arms.items()},
            "ms": {a:w["elapsed_ms"] for a,w in arms.items()},
            "hits": [task["frozen"]["hits"], task["int8"]["hits"]],
            "replays": [w["replays"] for w in arms.values()],
            "errors": panel.extract_counts({
                "guard_proofs": task.get("guard_proofs", []), "audit": task["audit"]
            }),
        }
        rows.append(row)
    return {
        "block": index, "stationary": install(raw, path),
        "config": raw["pv"], "spec": spec, "rows": rows,
    }


def validate_group(x, spec, matching):
    idx = x["block"]
    assert 0 <= idx < 16 and x["spec"] == spec["batches"][idx]
    assert x["stationary"]["details"]["fresh_driver"] == sha256(stage_fresh.generate()).hexdigest()
    static_audit.inspect(x["stationary"], matching)
    c = x["config"]
    assert c["task_sha"] == stage_fresh.ADAPTER and c["benchmark"] == x["spec"]
    assert c["depth_policy"] == panel.PLAN and c["fixed_kv"] == x["stationary"]["details"]
    assert c["natural"] and c["no_expand"] and c["task_count"] == 64
    assert c["board"] == panel.INFO["board"] and c["contexts"] == [16384,24576,32768]
    assert not c["wide"] and not c["capture"]
    assert all(c[k] == panel.PLAN["digests"][label] for k,label in (
        ("mid_sha", "mid"), ("sha","long"), ("three_sha","short")
    ))
    name = SETS[idx//8]
    start = (idx%8)*64
    samples = x["rows"]
    assert len(samples) == 64
    for j, row in enumerate(samples):
        assert [row["item"], row["cluster"]] == spec["selection"][name]["items"][j+start]
        assert row["domain"] == name and row["order"] == order(j)
        assert row["hits"] == [[0, 0], [144, 144]] and row["replays"] == [[127,127]]*3
        assert set(row["scores"]) == set(row["ms"]) == set(ARMS)
        for arm in ARMS:
            exact, f1, length = row["scores"][arm]
            assert exact in (0, 1) and 0 <= f1 <= 1 and (not exact or f1 == 1)
            assert 0 <= length <= 128 and isinstance(length, int)
            native.timing(row["ms"][arm])
    stats = panel.error_stats(r["errors"] for r in samples)
    assert stats["n"] == 64 * 288
    return stats


def summarize(rows, name):
    assert name in SETS and rows and all(row["domain"] == name for row in rows)
    n = len(rows)
    metrics = np.array([[r["scores"][k][:2] for k in ARMS] for r in rows], dtype=float)
    times = np.array([[r["ms"][k] for k in ARMS] for r in rows], dtype=float)
    by_cluster = {}
    for i, row in enumerate(rows):
        key = row["cluster"] if name == "squad" else row["item"]
        by_cluster.setdefault(key, []).append(i)
    groups = list(by_cluster.values())
    totals = np.stack([metrics[q].sum(axis=0) for q in groups])
    widths = np.array(list(map(len, groups)))
    means = metrics.mean(axis=0)
    rng = np.random.default_rng(212211)
    draws = []
    for _ in range(40):
        z = rng.integers(len(groups), size=(125, len(groups)))
        draws.append(totals[z].sum(axis=1)/widths[z].sum(axis=1)[:,None,None])
    samples = np.concatenate(draws, axis=0)
    paired = {}
    for i in (0, 1):
        delta = 100*(means[2]-means[i])
        boot = 100*(samples[:,2]-samples[:,i])
        correct = metrics[:,:,0]
        wins = int((correct[:,2] > correct[:,i]).sum())
        losses = int((correct[:,2] < correct[:,i]).sum())
        paired["pv-"+ARMS[i]] = w8_compare.outcome(
            n, int(correct[:,i].sum()), int(correct[:,2].sum()),
            delta.tolist(), np.quantile(boot, [.025,.975], axis=0).tolist(), wins, losses,
        )
    middle = np.median(times, axis=0)
    return {
        "n": n, "units": len(groups),
        "scores": {arm: [int(metrics[:,j,0].sum()), float(means[j,1])] for j,arm in enumerate(ARMS)},
        "paired": paired,
        "medians_ms": {arm: middle[j].tolist() for j, arm in enumerate(ARMS)},
        "c8_over_pv": (middle[1]/middle[2]).tolist(),
        "saved_ms": np.median(times[:,1]-times[:,2], axis=0).tolist(),
        "wins": (times[:,1] > times[:,2]).sum(axis=0).tolist(),
    }


def exact_file(path, data):
    if path.exists():
        assert panel.load(path) == data
    else:
        panel.save(path, data)


def check_domain(folder, spec, matching, name):
    start = 8*SETS.index(name)
    src = panel.load(folder / f"{name}.json")
    assert src["start"] == start
    native.check_config(src, "short")
    assert src["batches"] == spec["batches"][start:start+8]
    assert len(src["source"]) == 64
    seen = set()
    rows, stats = [], []
    for i in range(start, start+8):
        doc = panel.load(folder / f"block{i:02}.json.gz")
        assert doc["block"] == i and doc["control"] == src["source"]
        assert doc["stationary"]["sha"] not in seen
        seen.add(doc["stationary"]["sha"])
        stats.append(validate_group(doc, spec, matching))
        for row in doc["rows"]:
            row.pop("errors")
        rows.extend(doc["rows"])
    assert len(rows) == 512 and len({r["item"] for r in rows}) == 512
    result = summarize(rows, name)
    result["tensor_l2"] = panel.join(stats)
    assert result["tensor_l2"]["n"] == 512*288
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--mode", choices=(*SETS, "all"), default="all")
    p.add_argument("--block", type=int, choices=range(16))
    p.add_argument("--candidate", type=Path)
    p.add_argument("--native", type=Path)
    args = p.parse_args()
    folder = args.folder
    spec = manifest(folder / "manifest.json")
    disjoint(spec, native.OUT / "short.json")
    matching = panel.scale_ids(panel.read(panel.HOME / "fixed.json"))["dev_pv"]
    if args.block is not None:
        i = args.block
        name = SETS[i//8]
        assert args.mode in ("all", name)
        assert args.native and args.candidate
        raw, record = ref_doc(args.native, spec, i//8*8)
        doc = collect(i, spec, args.candidate, raw)
        doc["control"] = record["source"]
        validate_group(doc, spec, matching)
        exact_file(folder / f"{name}.json", record)
        path = folder / f"block{i:02}.json.gz"
        exact_file(path, doc)
        checked = panel.load(path)
        x = validate_group(checked, spec, matching)
        summary = dict(scores=summarize(checked["rows"], name)["scores"], layers=x)
    else:
        assert args.native is None and args.candidate is None
        names = SETS if args.mode == "all" else (args.mode,)
        summary = {k:check_domain(folder, spec, matching, k) for k in names}
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep validation enabled")
    main()
