"""Reconcile the public M183 and scheduled-projection MoE evidence on a CPU with Python 3.10+.

These checks tie records to one execution identity. They cannot replace a
replay of the private data. No report is produced from partial evidence
unless an explicit --through stage is requested.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import fmean

from evidence_review import bind, near
from milestone import combine, timings, vendor
from study_protocol import stamp, projection_signature, reserve

STAGES = ("fixed", "primary", "independent", "rebuild")
ARM = "p_top8+cross"
RECIPE = ARM.split("+")[0]


def audit_operator(lock, fixed, op, dec, co, elf, arm=ARM):
    recipe = arm.removesuffix("+cross")
    identity = lock["identity"]
    assert identity["candidate"] == arm and identity["decode_pair"] == "rgt"
    assert identity["packing"] == [16, 64] and identity["packed_decode"] == 164
    assert lock["allowed_capture_pairs"] == 1
    assert fixed["source"] == lock["precheck"]["fixed"]
    assert fixed["proof"] == identity["op"]
    assert fixed["commit"] == identity["source"] == elf["source"]
    assert elf["record"] == identity["shared"] and elf["verified"]
    assert fixed["bus"] == lock["precheck"]["bus"] == elf["bus"]
    merged = {}
    for tag, report in (("op", op), ("decode", dec), ("shared", co)):
        assert report["sha256"] == identity[tag]
        assert report["study"] == fixed["commit"] and report["bus"] == fixed["bus"]
        assert report["fixture"] == op["fixture"]
        for k, v in report["libraries"].items():
            assert merged.setdefault(k, v) == v
    assert merged == identity["hip"]
    assert dec["checks"]["rgt"] == [0] * 12 and co["checks"]["forward_p"] == [0] * 8
    assert co["producer_modes"]["forward_p"] == [13,164]
    assert co["comparison"] == ["projected","ids","prob","out","codes","scale","full_chain","unlogged"]
    b = op["binaries"]
    assert b["p_top8"] == b["p_u1"] and op["reference"] == b["s296"]
    assert recipe in ("p_top8", "p_issue", "p_duet") and arm == recipe + "+cross"
    proof = {"s296": b["s296"], "p_top8+cross": b["p_top8"]}
    if arm != ARM:
        proof["p_issue+cross"] = b["p_issue"]
        if recipe == "p_duet":
            proof[arm] = b[recipe]
        assert ("down_issue" in op) == (recipe == "p_duet")
        assert all(t["selection_bits"] == [0]*8 for t in op["site_checks"].values())
        assert projection_signature(proof,op["gate_issue"],op.get("down_issue"),op.get("wave_budget")) == identity["issue"]
    else:
        assert "issue" not in identity
    assert stamp(proof) == identity["code"] and reserve(identity) == lock["independent"]
    audit = fixed["projection_audit"]
    assert audit["arm"] == arm and audit["binaries"] == b[recipe]
    if "wave_budget" in op:
        from ffn_budget import require,lab_request
        require(dict(wave_budget=lab_request(op),norm=op["norm"]),audit)
    else:
        assert "wave_budget" not in audit
    assert audit["pitch"] == {"calls": 192, "stride": 2112}
    assert audit["down_panel"] == {"calls": 192, "mode": 60}
    assert audit["selection"] == dict(variant=8, calls=192, checked=192, sha256=merged["ffn_top8"])
    seen = audit["verified"]
    assert audit["calls"] == seen["launches"] == 192 and seen["untimed"]
    assert seen["route_elements"] == 192 * 65536
    assert seen["gate_elements"] == seen["route_elements"] * 768
    assert seen["down_elements"] == seen["route_elements"] * 2048
    if b[recipe]["encode"] != b["s296"]["encode"]:
        from ffn_encoder_live import validate
        assert recipe == "p_duet"
        validate(op)
        assert seen["encode_elements"] == seen["gate_elements"]
        assert seen["scale_elements"] == seen["route_elements"]
    assert seen["bit_differences"] == 0
    assert all(v == b["s296"][k] for k, v in seen["reference"].items())
    capture = fixed["decode_capture"]
    assert capture["shared_dw"] == identity["shared"]
    assert capture["decode_validation"] == identity["decode"]
    assert capture["packing"]["panel"] == identity["packing"]
    overrides = capture["overrides"]
    assert stamp(overrides) == identity["overrides"]
    assert overrides["gate"]["layout"] == 87 and overrides["gate"]["kernel_mode"] == 13
    assert overrides["tail"]["mode"] == 164
    for key, lib in (("gate", "ffn_product"), ("tail", "ffn_tail")):
        assert overrides[key]["library"] == merged[lib] == elf["binary"][lib]["library"]
    checks = op["site_checks"]
    assert set(checks) == {"0", "60", "120", "191"}
    assert all(d["checks"][recipe]["exact"] and d["timed_output_exact"] for d in checks.values())
    peak = max(d["checks"][recipe]["output_l2"] for d in checks.values())
    assert 0 <= peak < .01 and vendor(op, recipe)
    return peak


def audit_observer(lock, dev, witness, arm=ARM):
    assert witness["verified"] and witness["timing_ineligible"] and witness["development_only"]
    assert dev["source"] == witness["timed_receipt"] == lock["precheck"]["development"]
    assert witness["observer_commit"] == witness["timed_commit"] == lock["identity"]["source"]
    assert witness["identical_projection_binaries"] and witness["identical_overrides"]
    assert not witness["changed_overlay"]
    assert witness["prompts"] == dev["arms"][arm]["same_as_s296"] == 16
    assert witness["replays"] == dev["replays"] == 127 and witness["layers"] == 48
    assert witness["comparisons"] == 16 * 48 * 127
    assert set(witness["unequal_words"]) == set(witness["matched_fields"])
    assert len(witness["matched_fields"]) == 10 and not any(witness["unequal_words"].values())


def audit_panel(lock, agg, blocks, panel, arm=ARM):
    assert bind(lock, agg, blocks, panel) == arm
    assert agg["bus"] == lock["precheck"]["bus"]
    stats = agg["summary"]
    assert stats["same_sequences"] == 384 and agg["sequence_test"]
    native = stats["pairs"][arm + "_vs_native"]["tasks"]["all"]
    versus = stats["pairs"][arm + "_vs_s296"]
    assert versus["identical_128"] == 384
    assert stats["arms"][arm]["tasks"] == stats["arms"]["s296"]["tasks"]
    assert len(stats["shards_ms"]) == 6
    saved = versus["speed"]["wall_s"]
    near(fmean(stats["shards_ms"]), saved["saved_ms"])
    speed = stats["pairs"][arm + "_vs_bf16"]["speed"]["wall_s"]
    block = blocks["controls"]["bf16"]["seconds"]["wall_s"]
    return dict(ratio=speed["ratio"], paired_ci95=speed["ratio_ci95"],
                block_ci95=block["ratio_block_ci95"], saved_ms=saved["saved_ms"],
                positive_by_shard=min(stats["shards_ms"]) > 0,
                positive_ci=saved["saved_ci95_ms"][0] > 0,
                point_meets_target=speed["ratio"] >= lock["target"],
                both_lower_bounds_meet_target=min(speed["ratio_ci95"][0],
                   block["ratio_block_ci95"][0]) >= lock["target"],
                native_delta_pp=100 * native["delta"],
                native_lower95_pp=100 * native["ci95"][0], same_outputs=384)


def registration_sha(lock):
    # tally.save writes one JSON line in insertion order. The formal protocol
    # uses a different canonical digest for content comparisons.
    raw = json.dumps(lock, allow_nan=False) + "\n"
    return hashlib.sha256(raw.encode()).hexdigest()


def audit_rebuild(lock, op, clean, rebuilt, arm=ARM):
    recipe = arm.removesuffix("+cross")
    identity = lock["identity"]
    assert clean["verified"] and clean["identical_archives"]
    assert clean["recipe"] == recipe and clean["mode"] == "164"
    assert clean["tensors"]["archives"] == 6 and clean["tensors"]["different"] == 0
    assert clean["identity"]["ref"]["source"] == identity["s296"]
    assert clean["identity"]["study"]["source"] == identity["source"]
    assert clean["identity"]["study"]["tree"] == identity["checkout_tree"]
    assert clean["identity"]["study"]["raw_sha256"] == identity["raw_sha256"]
    assert clean["first"] == clean["second"] and clean["first"]["decode_sites"] == 508
    assert clean["libraries"] == identity["hip"] and clean["binaries"] == op["binaries"][recipe]
    for key, k in (("op", "op"), ("dec", "decode"), ("co", "shared")):
        first, second = clean["records"][key]
        lab = rebuilt[key]
        assert first == identity[k] and second == lab["sha256"] and second != first
        assert lab["study"] == identity["source"] and lab["fixture"] == op["fixture"]
        assert lab["bus"] == op["bus"]
        for lib, digest in lab["libraries"].items():
            assert digest == identity["hip"][lib]
    assert rebuilt["op"]["binaries"] == op["binaries"]
    if recipe=="p_duet":
        from ffn_budget import check_copy
        from milestone import external_wave
        assert external_wave(op)==external_wave(rebuilt["op"])
        check_copy(op,rebuilt["op"])
        assert clean.get("wave_budget")==op.get("wave_budget")
    assert rebuilt["dec"]["checks"]["rgt"] == [0] * 12
    assert rebuilt["co"]["checks"]["forward_p"] == [0] * 8
    for key, row in rebuilt["op"]["site_checks"].items():
        assert row["checks"][recipe] == op["site_checks"][key]["checks"][recipe]
        assert row["timed_output_exact"]
    return {k: v["ratio"] for k, v in vendor(rebuilt["op"], recipe, materialized=True).items()}


def audit_replica(lock, primary, solo, arm=ARM):
    identity = lock["identity"]
    assert not solo["development"] and solo["source"] == identity["source"]
    assert solo["name"] == arm and solo["graph_replays"] == 127
    assert solo["proof"] == identity["op"]
    assert solo["paired_sha256"] != solo["solo_sha256"]
    assert solo["binding"] == dict(registration=registration_sha(lock), primary=solo["paired_sha256"],
                                    identity=stamp(identity), count=384)
    assert solo["packing"]["per_layer"] and solo["packing"]["extra_allocated"] == 0
    assert solo["packing"]["layers"] == 48 and solo["packing"]["panel"] == [16, 64]
    assert solo["packing"]["mode"] == solo["single_copy"]["mode"] == 60
    assert solo["packing"]["bytes"] == 9 * 1024 ** 3
    assert solo["packing"]["largest_live_scratch"] == 384 * 1024 ** 2
    assert solo["single_copy"]["copies"] == 1
    assert not solo["single_copy"]["allow_recover_in_timing"]
    compared = solo["checked"]
    assert set(compared) == {"paired", "standalone"}
    for label, r in {**compared, "s296": solo["paired_s296"]}.items():
        baseline = primary["summary"]["arms"]["s296" if label == "s296" else arm]
        assert r["n"] == 384 and r["bus"] == primary["bus"]
        if label != "s296":
            assert r["identical_to_s296"] == 384
        assert r["domains"] == dict(hotpot=192, squad=96, lookup=96)
        assert r["correct"] == {k: baseline["tasks"][k]["hits"] for k in r["domains"]}
        t = r["mean_ms"]
        assert set(t) == {"prefill_s", "decode_s", "wall_s"}
        assert t["prefill_s"] > 0 and t["decode_s"] > 0
        assert t["wall_s"] >= t["prefill_s"] + t["decode_s"]
        if label != "standalone":
            for name, value in t.items():
                near(value, baseline["times"][name]["mean"] * 1000)
    return compared["standalone"]["mean_ms"]


def audit_resources(lock, solo, costs, sensors, arm=ARM, prefix="m183r"):
    """Bind requests, telemetry and binary receipts before comparing allocations."""
    identity = lock["identity"]
    builds = costs["build"]
    assert {k: b["binary"] for k, b in builds.items()} == identity["hip"]
    keys = {prefix+"dpair", prefix+"xpair", prefix+"deploy"}
    assert costs["runs"].keys() == sensors.keys() == keys
    raw = set()
    memory = {}
    for key in sorted(keys):
        session, info = costs["runs"][key], sensors[key]
        alone = key == prefix+"deploy"
        assert session["study"] == info["study"] == identity["source"]
        assert info["source"] == session["requests"] and info["trace"] == session["device"]
        raw.add(info["source"])
        assert info["period_s"] == session["observation_period_s"] > 0
        assert session["task"] == "natural" and session["inputs"] == (384 if alone else 768)
        assert session["standalone"] == session["single_copy"] == alone
        assert session["packing"]["extra_allocated"] == (0 if alone else 9 * 1024 ** 3)
        if alone:
            assert session["packing"] == solo["packing"]
            assert info["source"] == solo["solo_sha256"]
        elif key == prefix+"dpair":
            assert info["source"] == solo["paired_sha256"]
        assert set(info["arm"]) == ({arm} if alone else {"s296", arm})
        for sections in info["arm"].values():
            assert set(sections) == {"prefill", "decode"}
            for section in sections.values():
                assert 0 < section["measured"] <= 384 and section["readings"] >= section["measured"]
        libraries = session["library_sizes"]
        assert {k: x["sha256"] for k, x in libraries.items()} == identity["hip"]
        assert all(x["bytes"] == builds[k]["size"] for k, x in libraries.items())
        used = session["measured"]
        assert used["samples"] > 0 and 0 < used["median_mib"] <= used["max_mib"]
        memory[key] = used["max_mib"]
    assert len(raw) == len(keys)
    return dict(sampled_max_mib=memory,
                build_and_isa_s=sum(item["seconds_with_isa"] for item in builds.values()))


def audit_loads(lock, op, witness, data, prefix, through):
    from issue_receipt import checked_metadata
    identity = lock["identity"]
    arm = identity["candidate"]
    control = {"gate": checked_metadata(op["gate_issue"])}
    if arm == "p_duet+cross":
        control["down"] = checked_metadata(op["down_issue"])
    assert through in STAGES
    jobs = {"op": ("lab",0), "ab": ("fixed",16), "nat": ("natural",16),
            "one": ("fixed",12), "onenat": ("natural",16), "witness": ("natural",16)}
    receipts = {"op": identity["op"], "ab": lock["precheck"]["fixed"],
                "nat": lock["precheck"]["development"], "witness": witness["observed_receipt"]}
    if through != "fixed":
        jobs["dpair"] = ("natural",384)
    if through in ("independent","rebuild"):
        jobs["xpair"] = ("natural",384)
    if through == "rebuild":
        jobs.update(cop=("lab",0),deploy=("natural",384))
    seen = set()
    for name, (task,n) in jobs.items():
        info = data[prefix+name]
        solo = name in ("one","onenat","deploy")
        assert info["standalone"] == solo and info["value_audit"] == (name == "witness")
        assert info["serving"] == (task != "lab" and name != "witness")
        assert info["task"] == task and info["source"] == identity["source"]
        assert info["components"] == control
        assert info.get("wave_budget")==op.get("wave_budget")
        expected = {} if n == 0 else {arm:n} if solo else {"s296":n,arm:n}
        assert info["counts"] == expected and len(info["evidence"]) == 64
        assert info["evidence"] not in seen
        seen.add(info["evidence"])
        if name in receipts:
            assert info["evidence"] == receipts[name]
    return len(seen)


def check(directory, through="rebuild", prefix="m183r"):
    if not __debug__:
        raise RuntimeError("run without -O")
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,48}",prefix)
    def read(tag):
        return json.loads((directory / (tag + ".json")).read_bytes())
    def get(tail):
        return read(prefix + tail)
    lock, fixed, op, trace = map(get, ("selection", "ab", "op-op", "ab-timing"))
    arm = lock["identity"]["candidate"]
    if prefix == "m183r":
        assert arm == ARM
    else:
        assert arm in ("p_issue+cross","p_duet+cross")
    peak = audit_operator(lock, fixed, op, get("dec-op"), get("co-op"), get("co-elf"), arm)
    witness = read("m191-witness") if arm == ARM else get("-witness")
    audit_observer(lock, get("dev"), witness, arm)
    t = timings(fixed, trace)
    out = dict(through=through, source=t["study"], candidate=arm, peak_l2=peak,
               fixed_saved_ms=t["saved_ms"]["fixed_mean_ms"],
               prefill_layer_chunks=192, observed_decode_layer_steps=16 * 48 * 127)
    if arm != ARM:
        out["loaded_jobs"] = audit_loads(lock,op,witness,get("-loads"),prefix,through)
    if arm=="p_duet+cross" and op.get("encoding"):
        from flow import projection_launches
        out["counter_lds_and_wave_limits"]=projection_launches(op,get("-pmc"))
    if through == "fixed":
        return out
    p = get("d-aggregate")
    out["primary"] = audit_panel(lock, p, get("drobust"), "primary", arm)
    if through == "primary":
        return out
    out["independent"] = audit_panel(lock, get("x-aggregate"), get("xrobust"), "independent", arm)
    if through == "independent":
        return out
    assert through == "rebuild"
    from flow import bind_hip
    bind_hip(get("-dpmc")["projection"],get("co-elf"))
    result = combine(fixed, trace, op, get("-pmc"), get("-dpmc"))
    assert result == get("-accounting")
    rebuilt = {key: get("c" + key + "-op") for key in ("op", "dec", "co")}
    if arm=="p_duet+cross":
        from milestone import external_wave
        from cold_cost import split_builds
        info=get("-formal-cost")
        extra=info.get("operator_only",{})
        assert not (info["build"].keys() & extra.keys())
        roots=split_builds({**info["build"],**extra},lock["identity"]["hip"],external_wave(op))
        assert roots==(info["build"],extra)
    out["clean_ratios"] = audit_rebuild(lock, op, get("rebuild"), rebuilt, arm)
    solo = get("deploy")
    out["clean_single_ms"] = audit_replica(lock, p, solo, arm)
    out["resources"] = audit_resources(lock, solo, get("-formal-cost"), get("-sensors"), arm, prefix)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path(__file__).with_name("evidence"))
    parser.add_argument("--through", choices=STAGES, default="rebuild")
    parser.add_argument("--prefix",default="m183r")
    args = parser.parse_args()
    print(json.dumps(check(args.evidence, args.through, args.prefix), indent=2, allow_nan=False))
