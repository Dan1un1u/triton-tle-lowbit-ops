"""Inspect serialized requests before exporting anonymous four-arm evidence.

Worker traces and digest checks run on collection. The archive retains table
checks, the paired timings and per-tensor errors, not activation values,
prompts, answers, sequences or weights. CLI checks the archive independently.
"""

import argparse
import gzip
import json
import math
from pathlib import Path

import numpy as np

import calibrated_panel as driver
import mixed_depth
import native_audit
import short_audit as qa
from key_audit import BASE, digest, read, time_ok


ARMS = driver.ARMS
ORDERS = list(map(list, driver.ORDERS))
DIRECTIONS = ("reference", "propagated")
HOME = BASE / "diagnostics" / "calibrated"
INFO = read(BASE / "evidence" / "run.json")
PLAN = mixed_depth.plan()
TIME = ("prefill_s", "decode_s", "wall_s")
TIME_KEYS = ("prefill", "decode", "request")
TRACKED = tuple(sorted(qa.KEYS))
MATCHES = (
    ("stock_c8", "stock_pv"),
    ("stock_c8", "dev_c8"),
    ("dev_c8", "dev_pv"),
    ("stock_pv", "dev_pv"),
    ("stock_c8", "dev_pv"),
)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf8") + b"\n"
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=6, mtime=0)
    with path.open("xb") as fp:
        fp.write(raw)


def load(path):
    if path.suffix == ".gz":
        return json.loads(gzip.decompress(path.read_bytes()))
    return read(path)


def first_time_source():
    """Recover the preflight launcher identity, for its timed panel only."""
    import hashlib

    src = (BASE / "calibrated_panel.py").read_bytes()
    current = b'assert now["graph_fallbacks"] == prev["graph_fallbacks"] == {}'
    old = b'assert now["graph_fallbacks"]==prev["graph_fallbacks"]==0'
    assert src.count(current) == 1
    first = hashlib.sha256(src.replace(current, old)).hexdigest()
    assert first == "614395b53fbb1e15719fab0f822e9322717d09defc9e4d3685a8daff7d6bf494"
    return first


def scale_ids(x, *, first_time=False):
    assert x["joint_study"]
    pin = x["pv"]["joint_diagnostic"]
    if first_time:
        assert "tasks" not in x and not x["pv"].get("natural")
        assert pin["source"] == first_time_source()
        assert pin["runner"] == "1822a51f787b8dd015f8c19de6e9f8852089b328cd07496a19f77fe3540ac667"
        assert pin["probe"] == "848d48d48df5bcf8b5b760ded02f8117d61ced0f3725c83376f2ae3a5b2c4c9b"
    else:
        assert pin["source"] == digest(BASE / "calibrated_panel.py")
    assert pin["template"] == digest(BASE / "both_live.py")
    assert pin["input_hash"] == driver.key_live.REQUEST
    assert pin["scales"] == [driver.key_live.SCALES, driver.value_live.SCALES]
    assert pin["orders"] == ORDERS
    assert len(pin["runner"]) == len(pin["probe"]) == 64
    tables = x["tables"]
    assert set(tables) == {"stock_kv", "dev_kv"}
    out = {}
    for tag, group in tables.items():
        assert len(group) == 2
        for j, entry in enumerate(group):
            assert entry["rank"] == j and entry["mode"] == tag and entry["layers"] == 48
            assert len(entry["delta"]) == 2
            assert all(0 < n <= 48 * 256 and 0 < f < 1e6 for n, f in entry["delta"])
            assert all(len(entry[k]) == 64 for k in ("k", "v"))
        out[tag] = [[r["k"], r["v"]] for r in group]
    for a, b in zip(tables["stock_kv"], tables["dev_kv"], strict=True):
        assert a["k"] != b["k"] and a["v"] != b["v"] and a["delta"] == b["delta"]
    return {arm: out[arm.split("_")[0] + "_kv"] for arm in ARMS}


def check_meta(d, *, first_time=False):
    pv = d["pv"]
    assert d["physical_board"] == pv["board"] == INFO["board"]
    assert d["physical_devices"] == INFO["dies"]
    assert pv["depth_policy"] == PLAN and pv["layers"] == list(range(48))
    assert pv["no_expand"] and not pv["capture"] and not pv["wide"]
    assert pv["center_sha256"] == INFO["center_sha256"]
    assert pv["baseline"] == INFO["binaries"]["c8_s8"]
    assert (pv["mid_sha"], pv["three_sha"], pv["sha"]) == tuple(
        PLAN["digests"][k] for k in ("mid", "short", "long")
    )
    assert d["config"]["input_token_sha256"] == INFO["input_sha256"]
    assert d["config"]["checkpoint_index_sha256"] == INFO["checkpoint_index_sha256"]
    cfg = d["config"]["config"]
    assert cfg["tensor_parallel_size"] == 2
    assert cfg["compilation_config"]["cudagraph_mode"] == INFO["graph"] == "FULL_DECODE_ONLY"
    assert d["config"]["input_tokens"] == d["config"]["prefill_chunk"] == 32768
    assert d["config"]["output_tokens"] == 128 and d["config"]["versions"]["vllm"] == INFO["vllm"]
    assert d["prefill_swiglu_arms"] == ["pipe8"]
    return scale_ids(d, first_time=first_time)


def extract_counts(obj):
    proof = {(r, l, c): value for r, l, c, value in obj["guard_proofs"]}
    assert len(proof) == len(obj["guard_proofs"])
    seen = {}
    for rank, layer, ctx, err, norm, relative, p99, misses, flags in obj["audit"]:
        key = rank, layer, ctx
        assert key in qa.KEYS and key not in seen
        pr = proof.pop(key, None)
        qa.checked_proof(flags, pr)
        assert math.isclose(math.sqrt(err / norm), relative, rel_tol=1e-5)
        entry = [err, norm, p99, misses]
        if flags:
            entry.extend([flags, pr])
        seen[key] = entry
    assert not proof and set(seen) == qa.KEYS
    return [seen[key] for key in TRACKED]


def error_stats(samples):
    n = above = reject = flags = 0
    de = dn = 0.0
    peak = [-1, None]
    for row, group in enumerate(samples):
        for key, entry in zip(TRACKED, group, strict=True):
            assert len(entry) in (4, 6)
            e, b, q, count = entry[:4]
            assert min(e, q, count) >= 0 and b > 0 and math.isfinite(e + b + q)
            if len(entry) == 6:
                assert entry[4] > 0
                qa.checked_proof(entry[4], entry[5])
                flags += entry[4]
            val = math.sqrt(e / b)
            n += 1
            above += int(val >= 0.01)
            reject += count
            de += e
            dn += b
            if val > peak[0]:
                peak = [val, [row, *key]]
    return dict(n=n, peak=peak, global_l2=math.sqrt(de/dn), de=de, dn=dn, above=above, reject=reject, flags=flags)


def respond(row, mode):
    assert type(row["correct"]) is bool
    assert row["replays"] == [127, 127] and 0 <= row["response_tokens"] <= 128
    v = native_audit.metrics(row, mode)
    assert v[0] in (0, 1) and 0 <= v[1] <= 1
    if v[0]:
        assert v[1] == int(mode == "short")
    return [*v, row["response_tokens"]]


def check_input(case, ref, mode, index):
    # LongBench stores the pre-truncation length. The hashed model input
    # always consists of 32768 IDs, including for much longer documents.
    assert mode in ("short", "long")
    for k in ("id", "index", "input_sha", "kind", "tokens", "length_bin", "difficulty"):
        assert case[k] == ref[k], k
    assert case["index"] == index and len(case["input_sha"]) == 64
    assert (case["tokens"] >= 32768 if mode == "long" else case["tokens"] == 32768)


def collect(candidate, control, mode, number, manifest):
    assert mode in ("long", "short")
    if mode == "long":
        spec = INFO["benchmark"]["batches"][number]
        adapter = digest(BASE / "paired_tasks.py")
    else:
        spec = qa.data_plan(read(manifest))[number]
        adapter = qa.adapter_digest()
    d, bf = read(candidate), read(control)
    table = check_meta(d)
    qa.selected(d, spec, INFO, adapter, PLAN)
    assert spec["file"] == f"block{number:02}.json"
    baseline = [x for x in bf["tasks"] if x["block"] == spec["file"]]
    assert len(baseline) == len(d["tasks"]) == spec["count"]
    if mode == "short":
        qa.original(bf, spec, INFO)
    # long_pair asserts length 32768 on the actual token IDs before hashing.
    # LongBench's tokens metadata denotes the untruncated source length.
    assert d["config"]["input_tokens"] == bf["config"]["input_tokens"] == 32768
    rows = []
    for j, (case, ref) in enumerate(zip(d["tasks"], baseline, strict=True)):
        check_input(case, ref, mode, j)
        assert case["order"] == ORDERS[j % 4] and case["suite"] == 0
        assert case["reference_table"] == table["dev_pv"]
        ident = native_audit.item_id(case, mode)
        domain = "long" if mode == "long" else case["kind"]
        row = {
            "index": j, "item": ident, "domain": domain, "order": case["order"],
            "cluster": case["length_bin"][:16] if domain == "squad" else ident,
            "scores": {"bf16": respond(ref, mode)}, "times": {},
        }
        for a in ARMS:
            x = case[a]
            assert x["table"] == table[a]
            assert x["hits"] == ([0, 0] if a.endswith("c8") else [144, 144])
            row["scores"][a] = respond(x, mode)
            time_ok(x["elapsed_ms"])
            row["times"][a] = x["elapsed_ms"]
        row["errors"] = {tag: extract_counts(case[tag]) for tag in DIRECTIONS}
        rows.append(row)
    return {
        "mode": mode, "number": number, "source": [digest(candidate), digest(control)],
        "joint_study": d["joint_study"], "tables": d["tables"],
        "pv": {k: d["pv"][k] for k in ("benchmark", "joint_diagnostic", "task_sha")},
        "rows": rows,
    }


def traces(doc, mode, short_specs=None):
    hashes = scale_ids(doc)
    assert doc["mode"] == mode and len(doc["source"]) == 2
    assert all(len(x) == 64 for x in doc["source"])
    pv = doc["pv"]
    is_short = mode == "short"
    batch = doc["number"]
    adapter = qa.adapter_digest() if is_short else digest(BASE / "paired_tasks.py")
    assert pv["task_sha"] == adapter
    if is_short:
        specs = short_specs or native_audit.plans(mode)
    else:
        specs = INFO["benchmark"]["batches"]
    assert pv["benchmark"] == specs[batch]
    group = doc["rows"]
    assert len(group) == specs[batch]["count"]
    assert len({x["item"] for x in group}) == len(group)
    for j, row in enumerate(group):
        assert row["index"] == j and row["order"] == ORDERS[j % 4]
        domain = row["domain"]
        assert domain == (("squad" if batch < 8 else "hotpot") if is_short else "long")
        assert len(row["item"]) == (20 if is_short else 16)
        if domain == "squad":
            assert len(row["cluster"]) == 16
        else:
            assert row["cluster"] == row["item"]
        assert set(row["scores"]) == set(ARMS) | {"bf16"}
        for ok, second, length in row["scores"].values():
            assert 0 <= length <= 128 and ok in (0, 1) and 0 <= second <= 1
            if ok:
                assert second == int(is_short)
        assert set(row["errors"]) == set(DIRECTIONS)
        assert set(row["times"]) == set(ARMS)
        for times in row["times"].values():
            time_ok(times)
    return hashes["dev_pv"]


def block_stat(d, short_specs=None):
    rows = d["rows"]
    traces(d, d["mode"], short_specs)
    return {
        "n": len(rows),
        "correct": {a: sum(x["scores"][a][0] for x in rows) for a in ("bf16", *ARMS)},
        "median": {a: np.median([x["times"][a] for x in rows], axis=0).tolist() for a in ARMS},
        "layers": {k: error_stats(x["errors"][k] for x in rows) for k in DIRECTIONS},
    }


def check_fixed_worker(arm, x, pv, table):
    assert x["table"] == table and x["decode_graph_replays"] == 127
    assert x["output_token_sha256"] == INFO["trajectory_sha256"]
    candidate = arm.endswith("_pv")
    mode = "int8" if candidate else "frozen"
    want = {
        (l, c, mixed_depth.expected(pv, l, c))
        for l in range(48) for c in qa.CTX
    } if candidate else set()
    for w in ("pv_workers", "host_workers", "attention_dispatch", "fixed_decode_workers"):
        assert sorted(t["rank"] for t in x[w]) == [0, 1]
    for w in x["pv_workers"]:
        assert w["mode"] == mode and len(w["hits"]) == len(want)
        assert set(map(tuple, w["hits"])) == want
    for w in x["host_workers"]:
        assert w["verified_layers"] == 127 * 48 and w["graph_fallbacks"] == {}
    for w in x["fixed_decode_workers"]:
        assert w["replaced"] in (0, 128)
    assert 128 in [w["replaced"] for w in x["fixed_decode_workers"]]
    expected = {"16384": INFO["binaries"]["c8_f16"], "24576": pv["baseline"], "32768": pv["baseline"]}
    if candidate:
        expected = {str(c): mixed_depth.expected(pv, 47, c) for c in qa.CTX}
    for w in x["attention_dispatch"]:
        assert w["context_calls"] == dict.fromkeys(expected, 48)
        assert w["last_binaries"] == expected and w["expanded_layers"] == (0 if candidate else 48)
    t = [x[c] * 1000 for c in TIME]
    time_ok(t)
    return t


def fixed(file, *, first_time=False):
    doc = read(file)
    tables = check_meta(doc, first_time=first_time)
    assert doc["completed"] and doc["trajectory_sha256"] == INFO["trajectory_sha256"]
    assert doc["host_modes"] == ["arg_cache"] and not doc["pv"]["natural"]
    assert len(doc["warmups"]) == 2 and len(doc["samples"]) == 16
    gates = {}
    for arm in ARMS:
        checks = doc["full_tail_reference"][arm]
        assert sorted(x["rank"] for x in checks) == [0, 1]
        entries = []
        for k, label in (("checks", "relative_l2"), ("checks", "fixpipe_order_l2"),
                         ("full_checks", "relative_l2")):
            col = [v[label] for x in checks for v in x[k]]
            assert len(col) == (4 if k == "full_checks" else 6)
            assert all(0 <= v < 0.01 for v in col)
            entries.append(max(col))
        gates[arm] = entries

    data = {
        "source": digest(file), "joint_study": doc["joint_study"], "tables": doc["tables"],
        "pv": {"joint_diagnostic": doc["pv"]["joint_diagnostic"]},
        "graph": INFO["graph"], "trajectory": doc["trajectory_sha256"],
        "gates": gates,
    }
    for key in ("warmups", "samples"):
        data[key] = []
        for j, row in enumerate(doc[key]):
            assert row["order"] == ORDERS[j % 4]
            out = {"order": row["order"]}
            for arm in ARMS:
                out[arm] = check_fixed_worker(arm, row[arm], doc["pv"], tables[arm])
            data[key].append(out)
    return data


def paired_times(rows):
    arm_ms = {arm: np.array([r[arm] for r in rows]) for arm in ARMS}
    m = {arm: np.median(arm_ms[arm], axis=0) for arm in ARMS}
    gains = {}
    draws = np.random.default_rng(211264).integers(0, len(rows), (5000, len(rows)))
    for a, b in MATCHES:
        t = arm_ms[a] - arm_ms[b]
        meds = np.concatenate([np.median(t[idx], axis=1) for idx in np.array_split(draws, 40)])
        gains[a + "-" + b] = {
            "speed": (m[a]/m[b]).tolist(),
            "saved": np.median(t, axis=0).tolist(),
            "ci": np.quantile(meds, [0.025, 0.975], axis=0).tolist(),
            "faster": (t > 0).sum(axis=0).tolist(),
        }
    return {"n": len(rows), "median_ms": {k: v.tolist() for k, v in m.items()}, "paired": gains}


def check_fixed(doc, *, first_time=False):
    scale_ids(doc, first_time=first_time)
    assert doc["graph"] == INFO["graph"] and doc["trajectory"] == INFO["trajectory_sha256"]
    assert set(doc["gates"]) == set(ARMS)
    for v in doc["gates"].values():
        assert len(v) == 3 and all(0 <= t < 0.01 for t in v)
    assert len(doc["warmups"]) == 2 and len(doc["samples"]) == 16
    for kind in ("warmups", "samples"):
        for j, trial in enumerate(doc[kind]):
            assert trial["order"] == ORDERS[j % 4]
            for arm in ARMS:
                time_ok(trial[arm])
    return paired_times(doc["samples"])


def scoring(rows):
    # Confidence intervals are descriptive by domain. Resample whole
    # source articles for SQuAD and individual items in the other panels.
    labels = ("bf16", "native", *ARMS)
    rng = np.random.default_rng(210618)
    items = np.array([[row["scores"][a][:2] for a in labels] for row in rows])
    groups = {}
    for j, row in enumerate(rows):
        groups.setdefault(row["cluster"], []).append(j)
    counts = np.array(list(map(len, groups.values())))
    sums = np.stack([items[t].sum(axis=0) for t in groups.values()], axis=0)
    resampled = []
    for _ in range(40):
        indices = rng.integers(0, len(groups), (125, len(groups)))
        resampled.append(sums[indices].sum(axis=1)/counts[indices].sum(axis=1)[:,None,None])
    dist = np.concatenate(resampled)
    result = {
        "n": len(rows),
        "groups": len(groups),
        "totals": {
            a: [int(items[:, j, 0].sum()), float(items[:, j, 1].mean())]
            for j, a in enumerate(labels)
        },
        "contrasts": {},
    }
    for old, new in (*MATCHES, ("native", "stock_c8"), ("native", "stock_pv"), ("native", "dev_c8"),
                     ("native", "dev_pv"), ("bf16", "dev_pv")):
        i, j = labels.index(old), labels.index(new)
        diff = items[:, j] - items[:, i]
        sample = 100*(dist[:, j] - dist[:, i])
        result["contrasts"][new + "-" + old] = {
            "gain_pp": (100 * diff.mean(axis=0)).tolist(),
            "ci": np.quantile(sample, [0.025, 0.975], axis=0).tolist(),
            "won": int((diff[:, 0] > 0).sum()),
            "lost": int((diff[:, 0] < 0).sum()),
        }
    return result


def join(blocks):
    worst = max(range(len(blocks)), key=lambda j: blocks[j]["peak"][0])
    return {
        "n": sum(a["n"] for a in blocks),
        "above": sum(a["above"] for a in blocks),
        "reject": sum(a["reject"] for a in blocks),
        "flags": sum(a["flags"] for a in blocks),
        "peak": [blocks[worst]["peak"][0], worst, *blocks[worst]["peak"][1]],
        "global_l2": math.sqrt(math.fsum(a["de"] for a in blocks)/math.fsum(a["dn"] for a in blocks)),
    }


def path(mode, index, folder=HOME):
    return folder / mode / f"block{index:02}.json.gz"


def check_set(mode, folder, tables):
    original = read(native_audit.OUT / (mode + ".json"))
    native_audit.verify(original)
    matches = {a["item"]: a for a in original["matches"]}
    rows = []
    stats = {k: [] for k in DIRECTIONS}
    blocks = native_audit.plans(mode)
    for i, ref in enumerate(blocks):
        d = load(path(mode, i, folder))
        assert d["number"] == i and d["pv"]["benchmark"] == ref
        assert d["source"][1] == original["refs"][0 if mode == "long" else i]
        assert traces(d, mode, blocks) == tables
        for row in d["rows"]:
            same = matches.pop(row["item"])
            assert same["index"] == row["index"] and same["block"] == ref["file"]
            assert same["bf16"] == row["scores"]["bf16"][:2]
            row["scores"]["native"] = same["native"] + [same["tokens"]]
        for tag in DIRECTIONS:
            stats[tag].append(error_stats(r["errors"][tag] for r in d["rows"]))
        for row in d["rows"]:
            row.pop("errors")
        rows.extend(d["rows"])
    assert not matches and len(rows) == native_audit.EXPECTED[mode]
    by_group = {}
    for domain in sorted({r["domain"] for r in rows}):
        by_group[domain] = scoring([r for r in rows if r["domain"] == domain])
    return {
        "quality": by_group, "timing": paired_times([r["times"] for r in rows]),
        "errors": {k: join(v) for k, v in stats.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", default=HOME, type=Path)
    p.add_argument("--fixed", type=Path)
    p.add_argument("--initial-timing", type=Path, help="Archived timing process before the free-generation schema correction")
    p.add_argument("--mode", choices=("long", "short", "time", "all"), default="all")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--block", type=int)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--bf16", type=Path)
    a = p.parse_args()
    one = a.folder / "fixed.json"
    if a.block is not None:
        assert a.mode in ("short", "long")
        dest = path(a.mode, a.block, a.folder)
        specs = qa.data_plan(read(a.manifest)) if a.manifest and a.mode == "short" else None
        if a.candidate:
            x = collect(a.candidate, a.bf16, a.mode, a.block, a.manifest)
            block_stat(x, specs)
            save(dest, x)
        summary = block_stat(load(dest), specs)
    else:
        if a.fixed:
            x = fixed(a.fixed)
            check_fixed(x)
            save(one, x)
        evidence = read(one)
        ids = scale_ids(evidence)["dev_pv"]
        summary = {"fixed": check_fixed(evidence)}
        initial = a.folder / "initial_fixed.json"
        if a.initial_timing:
            data = fixed(a.initial_timing, first_time=True)
            check_fixed(data, first_time=True)
            save(initial, data)
        if initial.is_file():
            earlier = load(initial)
            first = earlier["pv"]["joint_diagnostic"]
            last = evidence["pv"]["joint_diagnostic"]
            assert all(first[k] == last[k] for k in ("runner", "probe", "template", "scales", "input_hash"))
            assert earlier["tables"]["dev_kv"][0]["k"] == ids[0][0]
            assert scale_ids(earlier, first_time=True)["dev_pv"] == ids
            summary["initial"] = check_fixed(earlier, first_time=True)
        for mode in ("long", "short"):
            if a.mode in ("all", mode):
                summary[mode] = check_set(mode, a.folder, ids)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep checks enabled")
    main()
