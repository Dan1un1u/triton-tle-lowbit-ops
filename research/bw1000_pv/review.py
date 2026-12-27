"""Regenerate and cross-check the BW1000 research results with no accelerator.

Run with a complete Git history, Python >= 3.10 and NumPy. Never executes any
stored shell command. --subset only inspects named sections, not the release.
"""

import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

import audit_bundle
import dual_check
import grid_check
import grid_proof
import result_tables
import same_card
import schedule_audit
import sensitive_check
import triad
from audit_bundle import cross, read, sha

HERE = Path(__file__).resolve().parent
E = HERE / "evidence"
TABLES = {
    "b65": "TABLES-928.md",
    "b74g": "TABLES.md",
    "b79h": "TABLES-1091.md",
    "b80h": "TABLES-1099.md",
    "b82h": "TABLES-1119.md",
}
SCRIPTS = {
    "sensitive": "3b7d7760db2c90e4f3d63c7fd54168d84677c00d",
    "dual": "ac8b82d85b7b4dd68dd6f30770bea8773c04060f",
    "grid": "66812c7e176cfd227e96d06fddad2362d43e275f",
    "triad": "ebb3629fe1d4916235a511d9524b852e7324eb09",
}


def get(name):
    return read(E / (name + ".json"))


def scripts(section, data, pin=None):
    pin = pin or SCRIPTS[section]
    assert "runner.py" in data and section + ".py" in data
    for name, h in data.items():
        assert name.endswith(".py") and Path(name).name == name
        blob = subprocess.check_output(["git", "show", pin + ":research/bw1000_pv/" + name], cwd=HERE)
        assert hashlib.sha256(blob).hexdigest() == h, (name, pin)


def original(name="handoff"):
    z = get(name)
    k = z["kernel"]
    assert k["same_code"] and k["frozen"]["variant123"] == k["rebuilt"]["variant123"]
    arm = []
    for role, line in [("frozen", "a"), ("rebuilt", "aa")]:
        x = z[line]
        assert x["device"] == z["a"]["device"] and x["image"] == get("b74g-receipt")["image"]
        assert x["binary"] == k[role]["so"]
        assert x["aiter_prefill"] == 192 and x["aiter_graph"] == 48 and x["graph_replays"] == 127
        assert [x[m] for m in ("token_query", "fragment123", "packed_k_decode")] == [144, 48, 48]
        op = x["operator"]
        assert (
            op["elements"] == 8192 * 32 * 128 and op["full_matches_ready"] and op["graph_replay_verified"]
        )
        assert 0 <= op["pytorch_l2"] < 0.01
        arm.append(x["speedups"]["wall_s"])
    return dict(aa_wall_ratios=arm)


def onboarding(prefix="onboard", tag="b74g"):
    x = get(prefix + "-check")
    r = get(prefix + "-receipt")
    p = get(tag + "-release")
    a = get(prefix + "-aa")
    z = original(prefix + "-aa")
    assert r["pci"] == a["aa"]["device"] != get(tag + "-receipt")["pci"]
    assert r["image"] == a["aa"]["image"]
    assert x["source"] == p["source"] and x["binary"] == p["binary"] == r["proof"]["binary"]
    assert (
        x["compiler"] == ["-DPV_FAMILY=" + str(p["family"])]
        and x["replays"] == 127
        and x["hits"] == audit_bundle.hits(p["variant"])
    )
    assert x["graph"] == audit_bundle.G and r["proof"]["sha256"] == sha(E / (prefix + "-replay.json"))
    audit_bundle.check_source(r, p["source"])
    identity = (p["variant"], p["binary"], r["proof"]["stage"])
    cross(audit_bundle.read_op(E / (prefix + "-tail.json"), (32768,), identity)[32768, "fp16"], x["tail"])
    rep = audit_bundle.read_op(E / (prefix + "-replay.json"), triad.KEYS, identity)
    cross({str(n): rep[n, "bf16"] for n in triad.KEYS}, x["production"])
    fixed = get(prefix + "-model")
    cross(audit_bundle.check_pair(fixed, get(prefix + "-trace"), r), x["fixed"])
    cross({k: statistics.median(v) for k, v in fixed["paired_saving_ms"].items()}, x["paired_saving_ms"])
    cross(audit_bundle.first_pairs(get(prefix + "-first-pair"), r), x["first_increment_ms"])
    return dict(**z, paired_ms=x["paired_saving_ms"], first_ms=x["first_increment_ms"])


def schedule():
    code = get("scope74-isa")
    for k, tag in [("protect", "b74g"), ("pickup", "b80h")]:
        assert code[k]["so"] == get(tag + "-release")["binary"]
    # Including two new default template arguments changed mangling.
    a = code["protect"]["functions"]
    b = code["pickup"]["functions"]
    assert len(a) == 3 and all(x in b.values() for x in a.values())
    proof = get("b80s-op")
    assert proof["binary"] == code["pickup"]["so"] and proof["verified"]
    out = {}
    for v in (1096, 1099, 1107):
        x = get("b80s-vs" + str(v))
        assert x["ids"] == [1017, v] and x["rounds"] == 20
        assert x["proof"] == sha(E / "b80s-op.json")
        assert x["binary"] == proof["binary"] and x["stage"] == proof["stage"]
        for w in x["ids"]:
            assert {
                (t["dtype"], t["keys"])
                for t in proof["tests"]
                if t["accuracy"][str(w)]["same_l2"] < 0.01 and t["tail"] == 256 and t["layer"] == 47
            } == {(d, n) for d in ("fp16", "bf16") for n in triad.KEYS}
        c = schedule_audit.analyze(x)
        cross(c, x["summary"])
        out[v] = c["wall_s"]["saved_ms"]
    return dict(paired_ms=out)


def tables(tag):
    s = result_tables.generate(E, tag)
    assert s == (HERE / TABLES[tag]).read_text(encoding="utf8")
    ops = get(tag + "-tail")
    v = get(tag + "-receipt")["variant"]
    t = next(x for x in ops["tests"] if x["dtype"] == "fp16")
    times = t["time"]["median_us"]
    full = times["vendor_full"] / times["pv" + str(v) + "_full"]
    runs = [get("natural-" + str(v) + s + "-summary") for s in ("", "b")]
    speeds = [x["paired"]["pv_vs_bf16"]["speed"]["wall_s"]["ratio"] for x in runs]
    if tag == "b80h":
        for suffix in ("", "b"):
            name = "natural-1099" + suffix
            for control in ("1017", "1091"):
                cross(
                    same_card.compare(get(name + "-pairs"), get("natural-" + control + suffix + "-pairs")),
                    get(name + "-vs-" + control),
                )
        assert full >= 1.2 and min(speeds) >= 1.5
    if tag == "b82h":
        assert full >= 1.2 and min(speeds) >= 1.5
    return dict(
        variant=v,
        tail_vs_fp16=full,
        wall_vs_bf16=speeds,
        hits=[r["quality"]["pv"]["all"]["hits"] for r in runs],
    )


def audit_sensitive():
    payload = get("sensitive-1017")
    answer = sensitive_check.analyze(payload, get("natural-1017-pairs"), get("natural-1017-guards"))
    scripts("sensitive", payload["parts"][0]["probe"])
    cross(answer, get("sensitive-1017-summary"))
    t = answer["metrics"]["all"]
    assert t["same_l2"]["exceed"] == 0
    return dict(tensors=t["count"], max_l2=t["same_l2"]["maximum"])


def audit_dual():
    data = get("dual-1099")
    scripts("dual", data["probe"])
    answer = dual_check.analyze(data)
    cross(answer, get("dual-1099-summary"))
    assert answer["launch_pairs"] == 384 * 192
    return dict(elements=answer["elements"], bit_mismatches=answer["different_bf16"])


def audit_triad():
    data = get("triad")
    scripts("triad", data["probe"])
    assert data["op"] == sha(E / "b80s-op.json")
    answer = triad.analyze(data)
    cross(answer, get("triad-summary"))
    return dict(paired_natural=answer["pairs"]["1099_vs_1017"]["wall_s"])


def guard_trials():
    import guard_review

    same = guard_review.paired_guards()
    cross(same, get("b82-ab-summary"))
    early = get("terms-pilot")
    scripts("terms", early["probe"], "0501bcedcf94ff36d889313258cb1fc5884ab4d4")
    pins = {81: "9bedada26caeb83934c44db41d8038174a850c5c", 82: "cdfb2c77232902f7a74a42a84384e2714c5cb145"}
    result = {}
    for n, pin in pins.items():
        scripts("thresholds", get(f"b{n}-thresholds")["probe"], pin)
        v = guard_review.verify(n)
        result[n] = dict(
            arms=len(v),
            worst_implementation=max(t["worst_implementation"] for t in v.values()),
            old_24k=v["1099"]["late_l2"],
            guard_variant=1119 if n == 82 else 1111,
            guard_24k=v["1119" if n == 82 else "1111"]["late_l2"],
        )
    return result


def fixed_activations():
    import guard_cross

    runs = [get(f"b82-cross-{v}") for v in guard_cross.ARMS]
    scripts("guard_cross", runs[0]["probe"], "6225dd0d456d4e76ff59c6528858b3402ade5c54")
    summary = guard_cross.analyze(runs, get("b82-thresholds"), sha(E / "b82-screen.json"))
    cross(summary, get("b82-cross-summary"))
    return dict(
        sites_per_trajectory=len(summary) // 2, changed=sum(bool(m["changed"]) for m in summary.values())
    )


def audit_grid():
    data = grid_check.load_many([E / f"grid-1099-{i}.json" for i in range(6)])
    scripts("grid", data["parts"][0]["probe"])
    grid_proof.match(
        data["parts"], grid_proof.identities("b80h", ["natural-1099", "b80h", "natural-1099b"])
    )
    s = grid_check.analyze(data, history=get("sensitive-1017"))
    cross(s, get("grid-1099-summary"))
    assert s["tensors"] == 384 * 192 and s["elements"] == 384 * 192 * 8192 * 32 * 128
    assert s["forced_tokens"] == 0 and s["decode_graphs"] == 384 * 127
    t = s["metrics"]["all"]
    assert t["same_l2"]["exceed"] == 0
    return dict(
        tensors=s["tensors"],
        maxima={k: t[k]["maximum"] for k in grid_check.METRICS},
        pv_ge_one_pct=t["pv_only_l2"]["exceed"],
    )


def owner1119():
    return onboarding("rep82", "b82h")


def triad1119():
    raw = get("triad-1119")
    scripts("triad", raw["probe"], "dc1383d604dcd4a30fc5c2d297e74f72930a4f88")
    assert raw["trial"] == 1119 and raw["op"] == sha(E / "b82-screen.json")
    answer = triad.analyze(raw)
    cross(answer, get("triad-1119-summary"))
    return dict(paired_natural=answer["pairs"]["1119_vs_1099"]["wall_s"], matches=answer["matches"])


def trajectory1099():
    import locate
    import outcomes
    import terms_check

    data = locate.archived()
    payload = get("terms-1099")
    scripts("terms", payload["probe"], "0501bcedcf94ff36d889313258cb1fc5884ab4d4")
    cross(terms_check.analyze(payload, data), get("terms-1099-summary"))
    groups = outcomes.analyze(data, get("natural-1099-pairs"))
    cross(groups, get("outcomes-1099"))
    return dict(peak_sites=sum(len(t["checked"]) for t in payload["samples"]), n=groups["total"])


def recall1119():
    import extra_recall

    raw = get("recall-1119")
    pin = "18dc85b1bcd4742089d974c99b89d1f3f3b3c853"
    assert raw["variant"] == 1119
    for key in ("old", "new"):
        rec = raw["receipts"][key]["receipt"]
        audit_bundle.check_source(rec, pin)
        assert rec["proof"]["binary"] == get("b82h-release")["binary"]
        assert rec["proof"]["sha256"] == sha(
            E / ("b82-screen.json" if key == "old" else "b82h-replay.json")
        )
    prompts = {x["meta"]["input_hash"] for x in get("natural-1119-pairs")["rows"]}
    assert prompts == {x["meta"]["input_hash"] for x in get("natural-1099-pairs")["rows"]}
    x = extra_recall.analyze(raw, prompts)
    cross(x, get("recall-1119-summary"))
    return dict(hits={k: a["hits"] for k, a in x["arms"].items()}, vs_native=x["vs"]["native"])


def exponent_control():
    """Check the matched P127 comparison, including distinct emitted instructions."""
    import events

    aa = original("b83-aa")
    report = get("b83-both-events")
    cross(events.summarize(get("b83-count")), report)
    identity = (1125, report["binary"], report["stage"])
    kernels = get("b83-isa")["kernels"]
    assert len(kernels) == 4
    exp_counts = {}
    for v, path in [(1119, 1185854464), (1125, 1185854464 + (1 << 16))]:
        profiled = report["symbols"][str(v)]
        assert f"675430482, {path}, 0, 161, false, false>" in profiled
        code = [k for k in kernels if f"ELi{path}ELi0ELi161E" in k["label"]]
        assert len(code) == 1
        kernel = code[0]
        assert kernel["ScratchSize"] == 0 and kernel["mmac"]["v_mmac_i32_16x16x32_i8"] > 0
        exp_counts[str(v)] = kernel["exponential"]
    assert exp_counts == {"1119": 64, "1125": 128}
    assert all(k["mmac"] == kernels[0]["mmac"] for k in kernels)
    for k in ("SQ_WAVES", "SQ_INSTS_VMEM_RD", "SQ_INSTS_VMEM_WR", "SQ_INSTS_LDS", "SQ_LDS_BANK_CONFLICT"):
        assert report["metrics"]["1119"][k]["median"] == report["metrics"]["1125"][k]["median"]

    def evaluate(record, keys, rounds):
        op = get(record)
        assert op["verified"] and op["args"]["variants"] == [1119, 1125]
        assert (op["binary"], op["stage"]) == identity[1:] and op["args"]["verify"]
        assert op["args"]["rounds"] == rounds
        coverage = {(n, dt) for n in keys for dt in ("fp16", "bf16")}
        results = {}
        for t in op["tests"]:
            key = t["keys"], t["dtype"]
            coverage.remove(key)
            assert (
                t["tail"] == 256 and t["layer"] == 47 and t["cache"] == dict(q=[0, 0], k=[0, 0], v=[0, 0])
            )
            tm = t["time"]
            assert tm["graph_batch"] == 2 and tm["graph_replay_verified"]
            for name, measurements in tm["samples_us"].items():
                assert len(measurements) == rounds and all(0 < z < float("inf") for z in measurements)
                assert statistics.median(measurements) == tm["median_us"][name]
            x = t["accuracy"]
            assert x["1119"]["shift_position"] == x["1125"]["shift_position"]
            for z in x.values():
                assert z["full_matches_ready"] and z["elements"] == 8192 * 32 * 128
                assert (
                    0 <= z["same_l2"] < 0.01 and 0 <= z["missing_l2"] < 0.01 and z["missing_waves"] == 8192
                )
            results[key] = tm["median_us"]
        assert not coverage
        return results

    tail = evaluate("b83-both-tail", (32768,), 21)[32768, "fp16"]
    evaluate("b83-both", triad.KEYS, 15)
    paired = get("b83-switch")
    assert paired["ids"] == [1119, 1125] and paired["rounds"] == 20
    assert paired["proof"] == sha(E / "b83-both.json")
    assert (paired["binary"], paired["stage"]) == identity[1:]
    timing = schedule_audit.analyze(paired)
    cross(timing, paired["summary"])
    groups = audit_bundle.tensors(lambda key: E / f"b83-{key}.json", identity, get("b83-receipt"))
    for name, summary in groups.items():
        assert summary["count"] == 576 and summary["normal_rescues"] == 1
        assert summary["metrics"]["same_l2"]["maximum"] < 0.01
        assert summary["metrics"]["exponent_l2"]["maximum"] == 0
    import guard_cost

    target = get("b83-receipt")
    label = "natural-1125"
    assert get(label + "-receipt")["proof"] == target["proof"]
    panel = audit_bundle.panel(E, label, identity, target)
    guard = guard_cost.analyze(panel, get(label + "-guards"))
    assert guard["variant"] == 1125 and guard["board"] == paired["board"]
    for which, keys in (("replay", triad.KEYS), ("tail", (32768,))):
        audit_bundle.read_op(E / f"{label}-{which}.json", keys, identity)
    qa = get("natural-1125-summary")
    extra_keys = set()
    for extra in ("challenge", "confirmation"):
        fresh = get("b83-" + extra)["by_request"]
        orig = get("b82h-" + extra)["by_request"]
        assert len(fresh) == 6 and fresh.keys() == orig.keys()
        for label, row in fresh.items():
            assert row["input_hash"] == orig[label]["input_hash"]
            assert row["count"] == orig[label]["count"] == 72
            extra_keys.add(row["input_hash"])
    assert len(extra_keys) == 12
    assert {r["meta"]["input_hash"] for r in panel["rows"]}.isdisjoint(extra_keys)
    evidence = audit_bundle.audit(E, "tensors", "b83")
    assert get("b83-release")["check_rescues"] and evidence["rescues"]
    for group in ("replay", "live", "challenge", "confirmation"):
        metrics = evidence[group]["metrics"]
        assert metrics["exponent_l2"]["maximum"] == 0
        for m in ("same_l2", "pv_only_l2", "algorithm_l2", "actual_l2"):
            assert metrics[m]["maximum"] < 0.01
    assert evidence["binary"] == identity[1]
    assert get("b83-receipt")["pci"] == get("b83-aa")["aa"]["device"]
    assert paired["board"] == int(get("b83-receipt")["pci"][5:7], 16)
    return dict(
        aa=aa,
        exp_insns=exp_counts,
        n=qa["n"],
        hits=qa["quality"]["pv"]["all"]["hits"],
        saved=guard["saved_prefill_wins"],
        paired_ms=timing["wall_s"]["saved_ms"],
        full_us=[tail[k + "_full"] for k in ("vendor", "frozen", "pv1119", "pv1125")],
    )


def matched_scores():
    """Scores across separate models. Do not use this to compare timings."""
    import score_contrast

    current = get("natural-1119-pairs")
    answer = {}
    for v in (1099, 1125):
        s = score_contrast.analyze(current, get(f"natural-{v}-pairs"))
        cross(s, get(f"scores-1119-vs-{v}"))
        answer[v] = {"same_128": s["identical_full_128"], **s["quality"]["all"]}
    return answer


def grid1119():
    import grid_compare
    import locate
    import outcomes

    data = grid_check.load_many([E / f"grid-1119-{i}.json" for i in range(6)])
    scripts("grid", data["parts"][0]["probe"], "cdfb2c77232902f7a74a42a84384e2714c5cb145")
    grid_proof.match(data["parts"], grid_proof.identities("b82h", ["rep82", "b82h", "supp82a", "supp82b"]))
    s = grid_check.analyze(data, variant=1119)
    cross(s, get("grid-1119-summary"))
    assert s["tensors"] == 384 * 192 and s["elements"] == 384 * 192 * 8192 * 32 * 128
    assert s["forced_tokens"] == 0 and s["decode_graphs"] == 384 * 127
    t = s["metrics"]["all"]
    assert t["same_l2"]["exceed"] == 0
    current = locate.archived(1119)
    cross(grid_compare.analyze(locate.archived(1099), current), get("grid-guard-comparison"))
    cross(outcomes.analyze(current, get("natural-1119-pairs")), get("outcomes-1119"))
    return dict(
        tensors=s["tensors"],
        maxima={k: t[k]["maximum"] for k in grid_check.METRICS},
        pv_ge_one_pct=t["pv_only_l2"]["exceed"],
    )


def pressure_dev():
    """The current checkout's own recovery path, independently matched to the pinned production trajectories."""
    import pressure

    source = "7d062e124a14fb45a4f0c7d09f899a48351d3432"
    r = get("dev82-receipt")
    assert r["scaffold"] == source
    cross(get("dev82-isa"), get("b82h-isa"))
    audit_bundle.check_source(r, source)
    x = get("dev82-check")
    assert x["compiler"] == ["-DPV_FAMILY=82"] and x["source"] == source and x["replays"] == 127
    assert x["hits"] == audit_bundle.hits(1119) and x["graph"] == audit_bundle.G
    assert x["binary"] == r["proof"]["binary"] and r["proof"]["sha256"] == sha(E / "dev82-replay.json")
    identity = (1119, x["binary"], r["proof"]["stage"])
    cross(audit_bundle.read_op(E / "dev82-tail.json", (32768,), identity)[32768, "fp16"], x["tail"])
    rep = audit_bundle.read_op(E / "dev82-replay.json", triad.KEYS, identity)
    cross({str(n): rep[n, "bf16"] for n in triad.KEYS}, x["production"])
    fixed = get("dev82-model")
    cross(audit_bundle.check_pair(fixed, get("dev82-trace"), r), x["fixed"])
    cross({k: statistics.median(v) for k, v in fixed["paired_saving_ms"].items()}, x["paired_saving_ms"])
    cross(audit_bundle.first_pairs(get("dev82-first-pair"), r), x["first_increment_ms"])
    proof = get("dev82-both")
    assert proof["verified"] and proof["args"]["variants"] == [1099, 1119]
    assert (proof["binary"], proof["stage"]) == identity[1:]
    want = {(n, d) for n in triad.KEYS for d in ("bf16", "fp16")}
    for t in proof["tests"]:
        want.remove((t["keys"], t["dtype"]))
        for v in proof["args"]["variants"]:
            acc = t["accuracy"][str(v)]
            assert 0 <= acc["same_l2"] < 0.01 and acc["full_matches_ready"] and acc["elements"] == 33554432
    assert not want
    counts = {}
    for v in [1099, 1119]:
        data = get(f"dev82-pressure-{v}")
        assert data["implementation"] == "b953a0c17fbb7bfe89d815e80a128a4d28abf00e"
        scripts("pressure", data["probe"], data["implementation"])
        assert data["variant"] == v and (data["binary"], data["stage"]) == identity[1:]
        assert data["tested"] == dict(
            pci=r["pci"], image=r["image"], replay=sha(E / "dev82-both.json"), variants=[1099, 1119]
        )
        assert all(
            data["capture"][k] == 48
            for k in ("matrix_key_decode", "matrix_value_decode", "packed_k_decode")
        )
        summary = pressure.validate(data)
        assert summary["at_least_one_percent"]["same_l2"] == 0
        counts[v] = summary["at_least_one_percent"]["pv_only_l2"]
        for sample in data["samples"]:
            s = sample["shard"]
            refs = get(f"grid-{v}-{s}")
            # An interrupted grid may have completed a strict prefix of its declared range.
            ((group, ref),) = [
                (part, row)
                for part in refs["parts"]
                for row in part["requests"]
                if (s, sample["index"]) == (row["shard"], row["index"])
            ]
            assert data["case_set"] == group["case_set"]
            assert all(
                ref[f] == sample[f] for f in ("domain", "input_hash", "output_hash", "graphs", "forced")
            )
            rows = sensitive_check.validate(ref, grid=True)
            for z in sample["checked"]:
                key = (z["keys"], z["layer"])
                cross(rows[key], {k: z[k] for k in refs["fields"]})
    assert counts == {1099: 5, 1119: 0}
    return dict(
        cases=len(pressure.CASES), tensors=summary["tensors"], above_pv=counts, fixed=x["paired_saving_ms"]
    )


def budget():
    """Recheck question sets, summed request times, and non-additive elapsed durations."""
    import math

    from time_budget import fingerprint

    data = get("b82-cost")
    assert set(data) == {"main", "repeat", "extra", "grid", "regression"}
    for group, q in data.items():
        jobs = q["jobs"]
        assert jobs[0]["start_ms"] == 0
        assert q["elapsed_ms"] == max(t["end_ms"] for t in jobs)
        assert q["sum_ms"] == sum(t["end_ms"] - t["start_ms"] for t in jobs)
        assert all(t["end_ms"] > t["start_ms"] >= 0 for t in jobs)
        if group != "grid":
            assert all(b["start_ms"] >= a["end_ms"] for a, b in zip(jobs, jobs[1:]))
    for name, tag in (
        ("main", "natural-1119-pairs"),
        ("repeat", "natural-1119b-pairs"),
        ("extra", "recall-1119"),
    ):
        rows = get(tag)["rows"]
        todo = {k: k for k in ("bf16", "native", "frozen")}
        if name == "extra":
            todo.update({"1099": "old", "1119": "new"})
        else:
            todo["1119"] = "pv"
        for t in data[name]["jobs"]:
            k = todo.pop(t["role"])
            assert t["kind"] == "requests" and t["n"] == len(rows)
            assert t["io"] == fingerprint(
                (z.get("meta", z)["input_hash"], z["values"][k]["output_hash"]) for z in rows
            )
            seconds = round(math.fsum(z["values"][k]["wall_s"] for z in rows), 6)
            assert t["requests_s"] == seconds and t["end_ms"] - t["start_ms"] >= 1000 * seconds
        assert not todo
    grid = data["grid"]["jobs"]
    assert len(grid) == 8 and sum(t["n"] for t in grid) == 384
    valid = {}
    for i in range(6):
        for part in get(f"grid-1119-{i}")["parts"]:
            rows = part["requests"]
            valid[fingerprint((m["input_hash"], m["output_hash"]) for m in rows)] = len(rows)
    for t in grid:
        assert t["role"] == "1119" and t["kind"] == "grid" and t["n"] == valid.pop(t["io"])
    assert not valid
    assert [t["role"] for t in data["regression"]["jobs"]] == ["1099", "1119"]
    for t in data["regression"]["jobs"]:
        samples = get("dev82-pressure-" + t["role"])["samples"]
        assert t["kind"] == "pressure" and len(samples) == t["n"] == 5
        assert t["io"] == fingerprint((m["input_hash"], m["output_hash"]) for m in samples)
    return dict(
        elapsed_minutes={k: round(v["elapsed_ms"] / 60000, 3) for k, v in data.items()},
        grid_card_hours=round(data["grid"]["sum_ms"] / 3600000, 3),
    )


def extreme_inputs():
    import cross_sites

    runs = [get(f"b82-sites-{v}") for v in (1099, 1119)]
    scripts("guard_cross", runs[0]["probe"], "4326fe954b42995bde43364d5de00a352305a07e")
    answer = cross_sites.analyze(runs, cross_sites.archives())
    cross(answer, get("b82-sites-summary"))
    return dict(
        requests=answer["requests"], sites=len(answer["sites"]), separate=answer["separate_rescue_outliers"]
    )


def qa_mix():
    """Post hoc check with the lookup questions excluded. No additional inputs."""
    import numpy as np
    import stage

    trial = get("natural-1119-pairs")["rows"]
    repeat = get("natural-1119b-pairs")["rows"]
    assert len(trial) == len({r["meta"]["input_hash"] for r in trial}) == 384

    def scores(rows):
        return {
            r["meta"]["input_hash"]: (
                r["meta"]["domain"],
                r["meta"]["shard"],
                [
                    (z["output_hash"], z["correct"], z.get("token_f1"))
                    for z in (r["values"][a] for a in stage.ARMS)
                ],
            )
            for r in rows
        }

    assert len(repeat) == 384 and scores(trial) == scores(repeat)
    qa = [r for r in trial if r["meta"]["domain"] in {"hotpot", "squad"}]
    assert len(qa) == 288
    rng = np.random.default_rng(261226)
    bins = []
    for d in ("hotpot", "squad"):
        for s in range(6):
            places = [i for i, r in enumerate(qa) if r["meta"]["domain"] == d and r["meta"]["shard"] == s]
            assert len(places) == stage.COUNTS[d]
            bins.append(rng.choice(places, (stage.N, len(places))).astype(np.int16))
    idx = np.hstack(bins)
    out = {"n": len(qa), "hits": {}, "token_f1": {}, "pairs": {}}

    def measure(x):
        return dict(delta=float(x.mean()), ci=np.percentile(x[idx].mean(1), [2.5, 97.5]).tolist())

    def values(arm, field):
        x = np.array([r["values"][arm][field] for r in qa], dtype=float)
        assert np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all()
        return x

    for arm in stage.ARMS:
        hit = values(arm, "correct")
        assert np.isin(hit, [0, 1]).all()
        f1 = values(arm, "token_f1")
        out["hits"][arm] = int(hit.sum())
        out["token_f1"][arm] = float(f1.mean())
        if arm != "pv":
            delta = values("pv", "correct") - hit
            out["pairs"][arm] = dict(
                won=int((delta == 1).sum()),
                lost=int((delta == -1).sum()),
                em=measure(delta),
                token_f1=measure(values("pv", "token_f1") - f1),
            )
    cross(out, get("qa-mix-1119"))
    return out


def triad1125():
    """All three policies share one engine. Check per-input guards too."""
    raw = get("triad-1125")
    scripts("triad", raw["probe"], "fd3d3dede434be04ae6f39396901a8d734a27ce5")
    assert raw["trial"] == 1125 and raw["op"] == sha(E / "b83-both.json")
    assert raw["board"] == get("b83-switch")["board"]
    assert raw["source"] == get("b83-release")["source"]
    assert raw["binary"] == get("b83-release")["binary"]
    answer = triad.analyze(raw)
    cross(answer, get("triad-1125-summary"))
    assert answer["matches"] == {"frozen": 384, "1119": 384, "1125": 384}
    assert len(answer["orders"]) == 6 and set(answer["orders"].values()) == {64}
    for v in ("1119", "1125"):
        events = get(f"natural-{v}-guards")["events"]
        expected = {(s, i): guard for s, i, *guard in events}
        assert len(expected) == len(events) == 384
        for r in raw["rows"]:
            assert r["values"][v]["guards"] == expected.pop((r["shard"], r["index"]))
        assert not expected
    assert answer["token_matches"] == get("scores-1119-vs-1125")["identical_full_128"]
    groups = {v: [] for v in ("1119", "1125")}
    for row in raw["rows"]:
        m = row["values"]
        assert m["1119"]["wall_s"] < m["1125"]["wall_s"] < m["frozen"]["wall_s"]
        for v in groups:
            assert m[v]["guards"][-1] == 0
            groups[v].append(m[v]["guards"][-2])
    key_group_means = {v: statistics.mean(g) for v, g in groups.items()}
    gaps = [abs(a - b) for a, b in zip(groups["1119"], groups["1125"], strict=True)]
    return dict(
        extra_groups=key_group_means,
        mean_abs_group_delta=statistics.mean(gaps),
        requests=answer["requests"],
        matches=answer["matches"],
        prefill_ms={k: d["prefill_s"]["mean_ms"] for k, d in answer["pairs"].items()},
        decode_ms={k: d["decode_s"]["mean_ms"] for k, d in answer["pairs"].items()},
        wall_ms={k: d["wall_s"]["mean_ms"] for k, d in answer["pairs"].items()},
    )


CHECKS = {
    "triad1125": triad1125,
    "qa_mix": qa_mix,
    "extreme_inputs": extreme_inputs,
    "budget": budget,
    "pressure_dev": pressure_dev,
    "grid1119": grid1119,
    "matched_scores": matched_scores,
    "exponent_control": exponent_control,
    "recall1119": recall1119,
    "trajectory1099": trajectory1099,
    "triad1119": triad1119,
    "owner1119": owner1119,
    "original": original,
    "onboarding": onboarding,
    "owner1099": lambda: onboarding("own99", "b80h"),
    "schedule": schedule,
    **{k: lambda name=k: tables(name) for k in TABLES},
    "sensitive": audit_sensitive,
    "dual": audit_dual,
    "triad": audit_triad,
    "grid": audit_grid,
    "guards": guard_trials,
    "fixed_inputs": fixed_activations,
}


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--subset", nargs="+", choices=list(CHECKS))
    a = p.parse_args()
    for name in a.subset or CHECKS:
        line = CHECKS[name]()
        print(name, json.dumps(line, allow_nan=False), flush=True)
    print("Selected checks only" if a.subset else "All archived BW1000 comparisons verified offline")


if __name__ == "__main__":
    main()
