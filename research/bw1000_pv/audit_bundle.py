"""Offline audit of BW1000 release evidence. No credentials, accelerator or model required."""

import argparse
import hashlib
import json
import math
import re
import statistics
import subprocess
from collections import Counter
from pathlib import Path

import events
import numerics
import stage
from capture_proof import PROBES
from receipt import read, sha
from risk import FRONT, first_layers

HERE = Path(__file__).resolve().parent
G = "FULL_DECODE_ONLY"
KEYS = (16384, 24576, 32768)
LAYERS = {str(k): 48 for k in KEYS}
MODES = {"fp16", "bf16"}


def hits(v):
    return {"8192": len(first_layers(v)) if v in FRONT else 0, **LAYERS}


def dispatched(v):
    return {k: n for k, n in hits(v).items() if n}


def lengths(v):
    return tuple(map(int, dispatched(v)))


def cross(a, b, path=""):
    """Allow only floating point evaluation noise, never missing keys or changed counts."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and {str(k) for k in a} == {str(k) for k in b}, path
        for k in a:
            cross(a[k], b[k] if k in b else b[str(k)], path + "/" + str(k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            cross(x, y, path + "/" + str(i))
    elif isinstance(a, float):
        assert math.isfinite(a) and math.isclose(a, b, abs_tol=5e-12, rel_tol=5e-12), path
    else:
        assert a == b, path


def read_op(path, fmt, identity):
    op = read(path)
    v, binary, source = identity
    assert op["stage"] == source and op["binary"] == binary and op["verified"]
    assert op["args"]["variants"] == [v] and op["args"]["tail"] == 256
    expect = {(n, d) for n in fmt for d in MODES}
    out = {}
    assert len(op["tests"]) == len(expect)
    for t in op["tests"]:
        q = t["keys"], t["dtype"]
        assert (
            t["layer"] == 47 and t["tail"] == 256 and t["cache"] == {"q": [0, 0], "k": [0, 0], "v": [0, 0]}
        )
        expect.remove(q)
        info = t["accuracy"][str(v)]
        assert (
            info["full_matches_ready"] and info["elements"] == numerics.N and info["missing_waves"] == 8192
        )
        assert info["rescued_waves"] == 0
        assert all(math.isfinite(info[k]) and 0 <= info[k] < 0.01 for k in ("same_l2", "missing_l2"))
        tm = t["time"]
        m = tm["median_us"]
        assert tm["graph_replay_verified"] and tm["graph_batch"] == 2
        assert op["args"]["rounds"] >= 11
        assert set(tm["samples_us"]) == set(m)
        for name, seq in tm["samples_us"].items():
            assert len(seq) == op["args"]["rounds"] and all(math.isfinite(x) and x > 0 for x in seq)
            assert statistics.median(seq) == m[name]
        out[q] = {}
        for mode in ("ready", "full"):
            base = m["vendor_" + mode]
            old = m["frozen_" + mode]
            cand = m[f"pv{v}_" + mode]
            out[q][mode] = dict(
                vendor_us=base,
                original_us=old,
                candidate_us=cand,
                speedup=base / cand,
                vs_frozen=old / cand,
            )
    assert not expect
    return out


def check_source(receipt, sha1):
    assert len(sha1) == 40 and int(sha1, 16)
    assert receipt["scaffold"] == sha1
    sources = {}
    for key in ("kernel_source", "integration_source", "op_source"):
        for name, h in receipt[key].items():
            assert sources.setdefault(name, h) == h and Path(name).name == name
            src = subprocess.check_output(["git", "show", sha1 + ":research/bw1000_pv/" + name], cwd=HERE)
            assert hashlib.sha256(src).hexdigest() == h, name


def panel(root, label, identity, targets, summary=True):
    v, binary, source = identity
    f = lambda key: root / f"{label}-{key}.json"
    receipt = read(f("receipt"))
    assert receipt["n"] == 384 and receipt["pair"] == "natural" and receipt["variant"] == v
    assert receipt["proof"]["sha256"] == sha(f("replay")) and receipt["proof"]["binary"] == binary
    assert receipt["proof"]["stage"] == source and receipt["hits"] == hits(receipt["variant"])
    for attr in ("image", "scaffold", "compile_flags", "kernel_source", "integration_source", "op_source"):
        assert receipt[attr] == targets[attr], attr
    bus = int(receipt["pci"][5:7], 16)
    x = read(f("pairs"))
    assert len(x["receipts"]) == 4
    controls = {r["arm"]: r for r in x["receipts"]}
    assert set(controls) == set(stage.ARMS)
    for arm, r in controls.items():
        assert r["board"] == bus and r["n"] == 384 and r["graph_mode"] == G
        assert r["lengths"] == [32768, 8192, 128] and r["graphs"] == 384 * 127 and r["forced_tokens"] == 0
        assert r["sampling"] == dict(temperature=0.0, min_tokens=0, max_tokens=128, ignore_eos=True)
        assert r["shards"] == list(range(6))
        assert r["cases"] == "5e4aae417ac07b5e6039e8bf8ace708cf924fc9ec99dc4cb2608a4e0eec36714"
    native = controls["native"]
    assert native["control"]["CompressedTensorsW8A8Int8MarlinMoEMethod"] == 48
    assert controls["bf16"]["aiter_prefill"] == 192 and max(controls["bf16"]["graph"].values()) >= 48
    for arm in ("pv", "frozen"):
        assert all(
            controls[arm]["capture"][k] == 48
            for k in ("packed_k_decode", "matrix_key_decode", "matrix_value_decode")
        )
    pv = controls["pv"]
    assert pv["binary"] == binary and pv["stage"] == source and pv["policy"] == receipt["policy"]
    total = 384 * sum(hits(v).values())
    assert pv["dispatches"] == total and pv["trace_digest"] == receipt["model_evidence"]
    assert pv["checked_heads"] == total * 4 if v >= 928 else pv["checked_heads"] in (0, total * 4)
    assert {k: len(t) for k, t in pv["coverage"].items()} == receipt["hits"]
    for key, layers in pv["coverage"].items():
        expected = first_layers(v) if key == "8192" and v in FRONT else range(hits(v)[key])
        assert layers == {str(i): 256 for i in expected}
    cases = x["rows"]
    assert len(cases) == len({r["meta"]["input_hash"] for r in cases}) == 384
    assert {(r["meta"]["shard"], r["meta"]["index"]) for r in cases} == {
        (i, j) for i in range(6) for j in range(64)
    }
    for r in cases:
        assert r["meta"]["board"] == bus and r["meta"]["cases"] == pv["cases"]
        assert set(r["values"]) == set(controls)
        for val in r["values"].values():
            assert all(math.isfinite(val[k]) and val[k] > 0 for k in stage.TIMES)
            assert len(val["output_hash"]) == 64
    assert Counter(r["meta"]["domain"] for r in cases) == {k: 6 * n for k, n in stage.COUNTS.items()}
    if summary:
        cross(stage.analyze(x), read(f("summary")), label)
    return x


def check_pair(data, trace, receipt):
    """Recalculate the paired estimate and check the profiled dispatch."""
    assert receipt["pair"] == "fixed" and receipt["n"] == data["rounds"] >= 10
    assert data["device"] == trace["device"] == int(receipt["pci"][5:7], 16)
    assert data["graph"] == receipt["graph"] == G
    assert data["replays"] == receipt["graph_replays"] == 127 and data["captured_packed_k"] == 48
    assert data["chunk"] == receipt["chunk"] == 8192
    assert data["hits"] == dispatched(receipt["variant"]) and receipt["hits"] == hits(receipt["variant"])
    assert trace["frozen"]["graph_layout"] == trace["pv"]["graph_layout"]
    assert trace["pv"]["observed"]["by_keys"] == data["hits"]
    assert trace["pv"]["observed"]["variant"] == receipt["variant"]
    assert data["policy"] == receipt["policy"] == trace["policy"]
    for arm in ("pv", "frozen"):
        one = trace[arm]
        assert one["replays"] == 127 and len(one["chunk"]) == 4
        for i, row in enumerate(one["chunk"], 1):
            assert row["kv"] == 8192 * i
            expected = receipt["hits"][str(row["kv"])] if arm == "pv" else 0
            assert row["calls"].get("pv_main", 0) == expected
            assert row["calls"].get("old_main", 0) == 48 - expected
            assert row["calls"].get("check_and_rescue", 0) == expected
    a, b = ([x for x in data["samples"] if x["arm"] == arm] for arm in ("frozen", "pv"))
    assert len(a) == len(b) == data["rounds"] == len(data["samples"]) // 2
    assert all(x["round"] == y["round"] == i for i, (x, y) in enumerate(zip(a, b, strict=True)))
    for key in stage.TIMES:
        for arm, rows in (("frozen", a), ("pv", b)):
            assert all(math.isfinite(x[key]) and x[key] > 0 for x in rows)
            assert statistics.median(x[key] for x in rows) == data["median"][arm][key]
        paired = [1000 * (x[key] - y[key]) for x, y in zip(a, b, strict=True)]
        cross(paired, data["paired_saving_ms"][key])
    return data["median"]


def checks(f, identity):
    v, binary, source = identity

    def evidence(name):
        x = read(f(name))
        assert x["binary"] == binary and x["stage"] == source
        return x

    stress = evidence("stress")
    assert stress["variant"] == v and len(stress["tests"]) == 2
    for rows in stress["tests"].values():
        assert len(rows) >= 13 and len(set(x["test"] for x in rows)) == len(rows)
        assert all(x["elements"] == numerics.N and 0 <= x["l2"] < 0.01 for x in rows)
        flags = {x["test"]: x["flags"] for x in rows}
        for k, count in (
            ("original", 0),
            ("unseen_step_at_0", 2048),
            ("unseen_step_at_4096", 1024),
            ("one_wave_per_head", 4),
            ("no_readable_pages", 8192),
            ("restored", 0),
        ):
            assert flags[k] == count
    causal = evidence("causal")
    assert causal["complete"] and len(causal["tests"]) == 2
    for check in causal["tests"]:
        assert check["variant"] == v and check["token_mask"] and check["checks"]
        for r in check["checks"]:
            assert r["prior_tokens_changed"] == r["prior_elements_changed"] == r["nonfinite"] == 0
    if v in FRONT:
        ftest = evidence("front-causal")
        assert ftest["complete"] and len(ftest["tests"]) == 2
        for x in ftest["tests"]:
            assert x["variant"] == v and len(x["checks"]) == 8
            for r in x["checks"]:
                assert r["prior_elements_changed"] == 0 and r["visible_elements_changed"] > 0
    eq = evidence("equiv")
    assert eq["complete"] and len(eq["tests"]) >= 2
    for t in eq["tests"]:
        assert t["reference"] == v and t["elements"] == numerics.N
        for r in t["results"].values():
            assert r["replays"] > 0 and not any(x for k, x in r.items() if k != "replays")
    perf = evidence("events")
    cross(events.summarize(read(f("counters"))), perf)
    assert set(perf["symbols"]) == {"123", str(v)}
    assert "block127" in perf["symbols"][str(v)]
    assert any(
        x["ScratchSize"] == 0 and x["mmac"].get("v_mmac_i32_16x16x32_i8", 0) > 0
        for x in read(f("isa"))["kernels"]
    )


def tensors(f, identity, receipt):
    proof = read(f("capture"))
    assert proof["live_capture_board"] == receipt["pci"]
    groups = {}
    for cohort, label in (("replay", "numerics"), ("live", "live-numerics")):
        files = {
            k: f(cohort + "-" + n)
            for k, n in (("base", "base"), ("squad96", "squad"), ("lookup277", "lookup"))
        }
        v = identity[0]
        summary = numerics.combine(files, v in FRONT)
        cross(summary, read(f(label)), label)
        assert (summary["variant"], summary["binary"], summary["stage"]) == identity
        assert summary["all"]["count"] == 3 * sum(hits(v).values())
        if v in FRONT:
            assert summary.get("frozen124_count", 0) == 3 * (48 - len(first_layers(v)))
        groups[cohort] = summary["all"]
        if cohort == "live":
            for k, path in files.items():
                probe = proof["probes"][k]
                assert probe["earliest_identical"] and probe["op"] == sha(path)
                live = probe["live"]
                assert live["hits"]["by_keys"] == dispatched(v) and live["graph_replays"] == 127
                assert (live["variant"], live["binary"], live["stage"]) == identity
                assert live["input_hash"] == PROBES[k]
                assert (k == "base" and probe["frozen"]["input_hash"] is None) or live[
                    "input_hash"
                ] == probe["frozen"]["input_hash"]
                assert live["q_16k_l0"] == probe["frozen"]["q_16k_l0"]
                if v in FRONT:
                    assert live["q_8k_l0"] == probe["frozen"]["q_8k_l0"]
    return groups


def out_of_sample(f, identity, confirm=False):
    part = "confirmation" if confirm else "challenge"
    c = read(f(part))
    assert (c["variant"], c["binary"], c["stage"]) == identity and not c["score"]
    import reserve

    rows = []
    v = identity[0]
    assert set(c["by_request"]) == set(reserve.CONFIRM_NAMES if confirm else reserve.NAMES)
    questions = reserve.CONFIRM if confirm else reserve.QUESTIONS
    assert len({x["input_hash"] for x in c["by_request"].values()}) == 6
    for index, digest in questions.items():
        assert c["by_request"]["squad" + str(index)]["input_hash"] == digest
    protected, unused = [], []
    for k, record in c["by_request"].items():
        initial = len(rows)
        filename = f(part + "-" + k)
        assert record["op"] == sha(filename)
        op = read(filename)
        assert op["verified"] and op["binary"] == identity[1] and op["stage"] == identity[2]
        assert len(op["tests"]) == (72 if v in FRONT else 24)
        assert {(t["keys"], t["layer"]) for t in op["tests"]} == {
            (n, i) for n in lengths(v) for i in (range(48) if n == 8192 else reserve.LAYERS)
        }
        for t in op["tests"]:
            assert t["dtype"] == "bf16" and t["tail"] == 256
            x = t["accuracy"][str(identity[0])]
            assert x["elements"] == numerics.N and x["full_matches_ready"]
            assert x["same_l2"] < 0.01 and x["missing_l2"] < 0.01
            use = t["keys"] != 8192 or t["layer"] in first_layers(v)
            (rows if use else unused).append(dict(request=k, keys=t["keys"], layer=t["layer"], **x))
            if not use:
                assert 0 <= t["frozen124_l2"] < 0.01
                protected.append(t["frozen124_l2"])
        actual = numerics.dist(rows[initial:])
        cross(actual, {n: record[n] for n in actual}, k)
    assert len(rows) == 6 * (24 + hits(v)["8192"])
    if unused:
        cross(numerics.dist(unused), c["excluded_first_alternatives"])
        assert c["frozen124_count"] == len(protected) and max(protected) == c["frozen124_max_l2"]
    cross(numerics.dist(rows), c["all"], part)
    return c["all"]


def first_pairs(d, receipt):
    v = receipt["variant"]
    assert d["binary"] == receipt["proof"]["binary"] and d["stage"] == receipt["proof"]["stage"]
    assert d["complete"] and d["graph"] == G and d["variant"] == v
    assert d["board"] == int(receipt["pci"][5:7], 16) and d["rounds"] >= 10
    assert d["chunk"] == 8192 and d["input_tokens"] == 32768 and d["output_tokens"] == 128
    assert len(d["samples"]) == 2 * d["rounds"] and len(d["forced_trajectory"]) == 64
    labels = ("tail_three", "all_four")
    result = {}
    for i, x in enumerate(d["samples"]):
        assert x["round"] == i // 2 and x["arm"] == labels[(i // 2 + i) % 2]
        assert x["graph_replays"] == 127 and x["pv"]["variant"] == v
        assert x["pv"]["by_keys"] == (LAYERS if x["arm"] == labels[0] else dispatched(v))
        assert x["pv"]["calls"] == sum(x["pv"]["by_keys"].values())
    for k in stage.TIMES:
        a, b = ([x[k] for x in d["samples"] if x["arm"] == l] for l in labels)
        assert all(math.isfinite(t) and t > 0 for t in a + b)
        for lab, t in zip(labels, (a, b), strict=True):
            assert statistics.median(t) == d["median"][lab][k]
        result[k] = statistics.median((x - y) * 1000 for x, y in zip(a, b, strict=True))
    return result


def checked_repairs(doc, identity, event):
    """Recompute the match between the raw flagged tensor and the fallback proof."""
    assert doc["verified"] and (doc["variant"], doc["binary"], doc["stage"]) == identity
    assert len(doc["tests"]) == 1
    result = doc["tests"][0]
    assert (result["keys"], result["layer"]) == (event["keys"], event["layer"])
    target = event["accuracy"][str(doc["variant"])]
    assert result["elements"] == target["elements"] == numerics.N
    assert result["graph_replays"] >= 3 and result["rescued_waves"] == target["rescued_waves"] == 1
    assert len(result["rows"]) == result["tokens"] == 1
    row = result["rows"][0]
    assert (row["token"], row["kv_head"]) == (0, 2)
    assert row["log2_mass_min"] < -58 and not row["unsafe_v"]
    cross(result["before_l2"], target["same_l2"])
    assert all(0 <= x < 0.01 for x in (row["effective_l2"], result["masked_l2"], result["effective_l2"]))
    return dict(
        layer=result["layer"],
        keys=result["keys"],
        repaired_l2=result["masked_l2"],
        full_l2=result["effective_l2"],
        min_log2_mass=row["log2_mass_min"],
    )


def rescue_checks(f, identity, summary, groups):
    checked = {}
    for grp, path in (("replay", "rescue"), ("live", "live-rescue")):
        assert summary[grp]["normal_rescues"] == 1
        flagged = [
            x for x in read(f(grp + "-base"))["tests"] if x["accuracy"][str(identity[0])]["rescued_waves"]
        ]
        assert len(flagged) == 1
        check = checked_repairs(read(f(path)), identity, flagged[0])
        assert check["full_l2"] <= summary[grp]["metrics"]["same_l2"]["maximum"]
        checked[grp] = check
    assert all(summary[g]["normal_rescues"] == 0 for g in groups[2:])
    return checked


def audit(root, level, release="b65"):
    assert re.fullmatch(r"b[0-9]+[a-z]?", release)
    f = lambda k: root / f"{release}-{k}.json"
    record = (
        read(f("release"))
        if release != "b65"
        else dict(
            variant=928,
            family=65,
            source="5e232212d9f13d67c1dc7bea77685195b9d61527",
            panels=["natural-928", "natural-928b"],
        )
    )
    receipt = read(f("receipt"))
    assert receipt["variant"] == record["variant"] and receipt["compile_flags"] == [
        "-DPV_FAMILY=" + str(record["family"])
    ]
    check_source(receipt, record["source"])
    assert receipt["proof"]["sha256"] == sha(f("replay"))
    identity = (record["variant"], receipt["proof"]["binary"], receipt["proof"]["stage"])
    if release != "b65":
        assert record["binary"] == identity[1]
    assert identity[2] == receipt["op_source"]["pv_stage.py"]
    for item in ("model", "trace"):
        data = read(f(item))
        assert (data["binary"], data["stage"]) == identity[1:]
    checks(f, identity)
    summary = {"source": receipt["scaffold"], "variant": identity[0], "binary": identity[1]}
    summary["tail"] = read_op(f("tail"), (32768,), identity)[32768, "fp16"]
    summary["real"] = {
        str(k): x
        for (k, t), x in read_op(f("replay"), lengths(identity[0]), identity).items()
        if t == "bf16"
    }
    summary["paired"] = check_pair(read(f("model")), read(f("trace")), receipt)
    if identity[0] in FRONT:
        summary["extra_first_saving_ms"] = first_pairs(read(f("first-pair")), receipt)
    if level == "pair":
        return summary
    summary.update(tensors(f, identity, receipt))
    summary["challenge"] = out_of_sample(f, identity)
    groups = ["replay", "live", "challenge"]
    if record.get("confirmation"):
        summary["confirmation"] = out_of_sample(f, identity, True)
        groups.append("confirmation")
        assert (
            len(
                {
                    x["input_hash"]
                    for arm in ("challenge", "confirmation")
                    for x in read(f(arm))["by_request"].values()
                }
            )
            == 12
        )
    for k in groups:
        assert summary[k]["metrics"]["same_l2"]["maximum"] < 0.01
    if record.get("check_rescues"):
        summary["rescues"] = rescue_checks(f, identity, summary, groups)
    if level == "tensors":
        return summary
    from guard_cost import analyze as guard_analysis
    from replication import compare as repeat_compare

    samples = []
    measurements = []
    runs = {}
    assert len(record["panels"]) == 2
    for label in record["panels"]:
        assert re.fullmatch(r"natural-[0-9]+[a-z]?", label)
        x = panel(root, label, identity, receipt)
        samples.append({r["meta"]["input_hash"] for r in x["rows"]})
        measurements.append(x)
        one = read(root / f"{label}-summary.json")
        runs[label] = dict(
            device=x["receipts"][0]["board"],
            hits={k: v["all"]["hits"] for k, v in one["quality"].items()},
            ratio=one["paired"]["pv_vs_bf16"]["speed"]["wall_s"],
            delta_native=one["paired"]["pv_vs_native"]["quality"]["all"],
        )
        guards = root / f"{label}-guards.json"
        if record.get("require_guards"):
            assert guards.is_file(), guards
        if guards.exists():
            runs[label]["guard_summary"] = guard_analysis(x, read(guards))
        read_op(root / f"{label}-replay.json", lengths(identity[0]), identity)
        read_op(root / f"{label}-tail.json", (32768,), identity)
    assert samples[0] == samples[1] and len({x["device"] for x in runs.values()}) == 2
    for extra in groups[2:]:
        assert samples[0].isdisjoint(t["input_hash"] for t in read(f(extra))["by_request"].values())
    summary["replication"] = repeat_compare(*measurements)
    summary["panels"] = runs
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE / "evidence")
    p.add_argument("--level", choices=("pair", "tensors", "all"), default="all")
    p.add_argument("--release", default="b65", help="Evidence prefix, e.g. b65")
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    print(json.dumps(audit(a.root, a.level, a.release), indent=2, allow_nan=False))
