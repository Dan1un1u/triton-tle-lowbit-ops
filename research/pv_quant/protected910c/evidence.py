"""Audit the 910C port from private run artifacts and emit only aggregate results.

Supply a relative file map under the server reports directory. The same map
can be used to import locally mirrored JSON reports (one per short name).
No prompts or model tensors go into the output. Python 3.9+ and stdlib only.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

import audit

MID = (16384,)
TAIL = (24576, 32768)


def logical_coverage():
    """Count visible query/key pairs on the normal path, with no padding."""
    result = {}
    keys = 512
    chunk = 8192
    full = 0
    quant = 0
    for end in (chunk, *MID, *TAIL):
        all_pairs = 0
        inner_pairs = 0
        for visible in range(end - chunk + 1, end + 1):
            # For t visible keys on the mixed route, pages 1..last-1
            # contribute exactly (last-1)*keys, last is zero-based.
            last = (visible - 1) // keys
            all_pairs += visible
            if end > chunk:
                inner_pairs += (last - 1) * keys
        result[str(end)] = {
            "pairs": all_pairs,
            "int8_pairs": inner_pairs,
            "pct": inner_pairs * 100.0 / all_pairs,
        }
        full += all_pairs
        quant += inner_pairs
    result["all"] = {"pairs": full, "int8_pairs": quant, "pct": quant * 100.0 / full}
    return result


def check_arms(op, candidate):
    assert op["completed"] and not op["config"].get("diagnose")
    assert op["config"]["board"] == candidate["config"]["board"]
    assert op["config"]["center_sha256"] == candidate["config"]["center_sha256"]
    assert op["config"]["wide"] == op["config"]["mid"] == candidate["config"]["mid"]
    assert op["config"]["contexts"] == list(MID if candidate["config"]["mid"] else TAIL)
    for n in ("pv8", "f16" if op["config"]["mid"] else "s8"):
        assert op["sha256"][n] == candidate["sha256"][n]


def archived_deep_control(tail):
    """Pair the earlier fixed-P accuracy by fixture hash. No cross-board timing."""
    raw = (
        (Path(__file__).resolve().parent.parent / "throughput_results.json")
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    digest = sha256(raw).hexdigest()
    assert digest == "1896215ba11b20e2de895f28bd540c8167fe18fb8c04c21bc5b1132e19ef1916"
    archive = json.loads(raw)
    old = archive["deep"]
    repeat = archive["repeat"]
    assert old["completed"] and repeat["completed"]
    assert old["query"] == 8192 and old["context"] == 32768
    assert old["binary_sha256"] == repeat["binary_sha256"]
    assert old["binary_sha256"]["s8"] == tail["sha256"]["s8"] == audit.S8
    result = {
        "record_sha256": digest,
        "older_die": old["hardware"]["logical_die"],
        "binary_sha256": old["binary_sha256"],
    }
    for rank in ["0", "1"]:
        earlier = old["ranks"][rank]
        now = tail["ranks"][rank]
        second = repeat["ranks"][rank]
        assert earlier["fixture_sha256"] == second["fixture_sha256"] == now["sha256"]
        ref = earlier["checks"]["normal"]
        alt = now["normal"]["pv8"]
        assert ref["rejects"] == alt["rejects"] == 0
        assert ref["finite"] and ref["full_vs_c8"]["finite"] and ref["old_flags_equal"]
        assert not alt["flag_diff"] and alt["reference"] == "s8"
        err = ref["full_vs_c8"]["complete"]
        assert err == second["checks"]["normal"]["full_vs_c8"]["complete"]
        assert alt["error"]["l2"] == now["stats"]["pv8"]["l2"]
        result[rank] = {
            "fixture": now["sha256"],
            "fixed_vs_c8_pct": 100 * err,
            "protected_vs_c8_pct": 100 * alt["error"]["l2"],
        }
    return result


def counters(d):
    # PipeUtilization is measured separately from the graph MemoryAccess run.
    # The latter counts traffic crossing interfaces, not physical HBM traffic.
    out = {}
    for mode, data in d["ranks"]["0"]["profiles"].items():
        out[mode] = {}
        for phase, fields in {
            "direct": [
                "Duration(us)",
                "aic_mac_time(us)",
                "aic_mte1_time(us)",
                "aic_mte2_time(us)",
                "aic_fixpipe_time(us)",
                "aiv_vec_time(us)",
                "aiv_mte3_time(us)",
                "aiv_mte2_time(us)",
            ],
            "graph": [
                "Duration(us)",
                "aic_GM_to_L1_datas(KB)",
                "aic_L0C_to_GM_datas(KB)",
            ],
        }.items():
            (main,) = [
                v
                for k, v in data[phase]["kernels"].items()
                if k.startswith("token_prefill_carried")
            ]
            out[mode][phase] = {k: main["median_counters"][k] for k in fields}
    return out


def panels(inputs, mid, tail):
    seen, summary = set(), {}
    for ctx_group, endpoint, typ in [(MID, mid, "mid"), (TAIL, tail, "tail")]:
        blocks = [inputs[f"{typ}_panel_{i}"] for i in range(4)]
        for i, d in enumerate(blocks):
            check_arms(d, endpoint)
            name = d["config"]["panel"]
            assert (name, typ) not in seen
            seen.add((name, typ))
            assert name == inputs[f"mid_panel_{i}"]["config"]["panel"]
            assert set(audit.panel(d)) == set(ctx_group)
        for ctx in ctx_group:
            rows = [
                ((i, r["rank"], r["layer"]), r["metrics"]["pv8"])
                for i, d in enumerate(blocks)
                for r in d["records"]
                if r["context"] == ctx
            ]
            overview = audit.aggregate(rows)
            overview["worst_input_rank_layer"] = overview.pop("worst_rank_layer")
            assert len(rows) == 384 and overview["over_budget"] == 0
            assert all(
                x["rejects"] == x["frozen_rejects"]
                and x["flag_diff"] == x["route_diff"] == 0
                for _, x in rows
            )
            head_l2 = [h for _, v in rows for h in v["heads"]]
            assert len(head_l2) == len(rows) * 16
            overview.update(
                fallback_tiles=sum(x["rejects"] for _, x in rows),
                total_tiles=1024 * len(rows),
                mask_mismatches=0,
                max_row_pct=100 * max(x["max_row"] for _, x in rows),
                max_head_pct=100 * max(head_l2),
                head_over_budget=sum(h >= 0.01 for h in head_l2),
                heads=len(head_l2),
                by_input=[audit.panel(d)[ctx] for d in blocks],
            )
            timed = [x for x in blocks[0]["records"] if x["context"] == ctx]
            # Every layer-rank is timed three times. Aggregate over instances,
            # not independent repetitions of a single synthetic layer.
            keys = ("f16" if ctx in MID else "s8", "pv8")
            if "panel_ms" in timed[0]:
                series = [[median(x["panel_ms"][k]) for x in timed] for k in keys]
                overview["isolated_whole_V_stage_graph_ms"] = {
                    "n": len(timed),
                    "runs": len(timed[0]["panel_ms"]["pv8"]),
                    "frozen": median(series[0]),
                    "candidate": median(series[1]),
                    "speedup": median(series[0]) / median(series[1]),
                    "faster": sum(a > b for a, b in zip(*series)),
                }
            summary[ctx] = overview
    return summary


def ablate(inputs, typ):
    """All switches are measured on the same complete layer/rank outputs."""
    variants = ("pv8", "inner16", "all8", "first_only", "recent_only", "uniform")
    blocks = [inputs[f"{typ}_abl_{i}"] for i in range(4)]
    endpoint = inputs[typ]
    base = "f16" if typ == "mid" else "s8"
    hashes = blocks[0]["sha256"]
    assert hashes["inner16"] == inputs[typ + "_matched"]["sha256"]["inner16"]
    assert len(set(hashes.values())) == len(hashes)
    for i, doc in enumerate(blocks):
        check_arms(doc, endpoint)
        assert doc["config"]["ablation"] and doc["sha256"] == hashes
        assert tuple(doc["config"]["names"]) == variants
        assert set(audit.panel(doc)) == set(endpoint["config"]["contexts"])
        pinned = inputs[f"{typ}_panel_{i}"]
        assert doc["config"]["panel"] == pinned["config"]["panel"]
        old = {
            (x["rank"], x["layer"], x["context"]): x["metrics"]["pv8"]
            for x in pinned["records"]
        }
        for x in doc["records"]:
            m = x["metrics"]
            original = old[x["rank"], x["layer"], x["context"]]
            assert m["pv8"]["sq_error"] == original["sq_error"]
            for name in variants:
                assert m[name]["sq_norm"] == original["sq_norm"]
                assert m[name]["common_fallback_exact"] and m[name]["matched_exact"]
    out = {"binary": hashes}
    for ctx in endpoint["config"]["contexts"]:
        out[ctx] = {}
        batch = [
            (i, rec)
            for i, doc in enumerate(blocks)
            for rec in doc["records"]
            if rec["context"] == ctx
        ]
        assert len(batch) == 384
        timed = [row["panel_ms"] for i, row in batch if not i]
        assert len(timed) == 96
        assert all(len(row[name]) == 3 for row in timed for name in (base, *variants))
        out[ctx]["isolated_ms"] = {
            name: median(median(row[name]) for row in timed)
            for name in (base, *variants)
        }
        for name in variants:
            rows = [((i, x["rank"], x["layer"]), x["metrics"][name]) for i, x in batch]
            summary = audit.aggregate(rows)
            summary["worst_input_rank_layer"] = summary.pop("worst_rank_layer")
            summary["flag_mismatches"] = sum(x["flag_diff"] for _, x in rows)
            summary["changed_route_rows"] = sum(x["route_diff"] for _, x in rows)
            summary["head_over_budget"] = sum(
                h >= 0.01 for _, x in rows for h in x["heads"]
            )
            out[ctx][name] = summary
    return out


def reference(data, endpoint, panel, proof=None):
    detail = audit.reference(data)
    assert set(detail) == set(endpoint["config"]["contexts"])
    assert panel["config"]["export_all"]
    target = endpoint["sha256"]["pv8"]
    if proof:
        assert proof["to"] == target and proof["identical"]
        assert all(x["binary"] == proof["from"] for x in data)
        assert len(proof["results"]) == len(data)
        assert {(x["rank"], x["layer"], x["context"]) for x in proof["results"]} == {
            (x["rank"], x["layer"], x["context"]) for x in data
        }
        assert all(len(x["sha256"]) == 64 for x in proof["results"])
    else:
        assert all(x["binary"] == target for x in data)
    per_layer = {
        (x["rank"], x["layer"], x["context"]): x["metrics"]["pv8"]
        for x in panel["records"]
    }
    for x in data:
        old = per_layer[x["rank"], x["layer"], x["context"]]
        assert abs(x["vs_c8"]["l2"] - old["l2"]) < 1.0e-6
        assert x["contract"]["l2"] < 0.01 and x["vs_c8"]["l2"] < 0.01
    for ctx, item in detail.items():
        del item["matched_fixed"]
        sub = [x for x in data if x["context"] == ctx]
        for k in ("archive_full", "full", "qk_only"):
            if all(k in x for x in sub):
                item[k] = audit.aggregate(
                    [((x["rank"], x["layer"]), x[k]) for x in sub]
                )
    return detail


def control(d, v2, checks):
    check_arms(d, v2)
    assert d["config"]["names"] == ["pv8", "inner16"]
    result = {"fp16_sha": d["sha256"]["inner16"], "profiles": counters(d)}
    for rank in ["0", "1"]:
        rec = d["ranks"][rank]
        for mode in ("pv8", "inner16"):
            assert rec["stats"][mode]["repeat"] and rec["stats"][mode]["rejects"] == 0
            for case in ["normal", "stress", "boundary"]:
                assert (
                    rec[case][mode]["rejection_exact"]
                    and not rec[case][mode]["flag_diff"]
                )
        summary = {
            field: audit.latency(rec[field]["inner16"], rec[field]["pv8"])
            for field in ["times", "ready"]
        }
        key = "f16" if d["config"]["mid"] else "s8"
        summary["against_frozen"] = {
            mode: audit.latency(rec["times"][key], rec["times"][mode])
            for mode in ("inner16", "pv8")
        }
        # Increment between matched paths, expressed as a share of net time saved.
        # This is an order-dependent decomposition, not isolated MAC throughput.
        saved = summary["against_frozen"]["pv8"]["left"] - summary["times"]["right"]
        summary["increment_fraction"] = (
            (summary["times"]["left"] - summary["times"]["right"]) / saved
            if saved > 0
            else None
        )
        (check,) = [row for row in checks if row["rank"] == int(rank)]
        assert check["rows"] == 8192 and check["ctx"] == max(v2["config"]["contexts"])
        for k in ("pv8/contract", "inner16/contract"):
            item = check["metrics"][k]
            assert item["count"] == 16 * 8192 and item["l2"] < 0.01
            summary[k + "_pct"] = 100 * item["l2"]
        result[rank] = summary
    return result


def cross_check_model(d, mid, tail):
    audit.setup_check(d["config"])
    assert d["host_modes"] == ["arg_cache"] and d["prefill_swiglu_arms"] == ["pipe8"]
    assert d["page_size"] == 512 and d["decode_graph_for_both_arms"] == "down"
    assert not d["native_first_16k"] and d["pv"]["no_expand"]
    assert d["physical_devices"] == [
        d["physical_board"] * 2,
        d["physical_board"] * 2 + 1,
    ]
    assert sorted(w["rank"] for w in d["pv_shadow"]) == [0, 1]
    assert d["pv"]["sha"] == tail["sha256"]["pv8"]
    assert d["pv"]["mid_sha"] == mid["sha256"]["pv8"]
    assert d["pv"]["center_sha256"] == tail["config"]["center_sha256"]
    assert d["physical_board"] == tail["config"]["board"]
    assert d["pv"]["contexts"] == list(MID + TAIL)
    assert d["pv"]["layers"] == list(range(48))
    assert len(d["pv_shadow"]) == 2
    verify_shadow_workers(d["pv_shadow"], d["pv"], check_target=True)


def verify_shadow_workers(proofs, cfg, check_target):
    assert sorted(w["rank"] for w in proofs) == [0, 1]
    for worker in proofs:
        assert worker["mode"] == "shadow"
        assert len(worker["hits"]) == len(audit.SITES)
        assert {(i, c) for i, c, _ in worker["hits"]} == audit.SITES
        for layer, c, binary in worker["hits"]:
            protected = cfg.get("shadow_guard") and layer in cfg["float_layers"]
            prefix = "inner_" if protected else ""
            assert binary == cfg[prefix + ("mid_sha" if c == 16384 else "sha")]
        rec = worker["checks"]
        assert len(rec) == len(audit.SITES)
        assert {(x["layer"], x["context"]) for x in rec} == audit.SITES
        assert all(
            x["rejection_exact"]
            and not x["flag_diff"]
            and (not check_target or x["l2"] < 0.01)
            for x in rec
        )


def document_accuracy(d, manifest):
    from longbench import DATA, TEMPLATE, shadow_cases

    assert manifest["data"] == DATA and manifest["template"] == TEMPLATE
    cases = shadow_cases(manifest["rows"])
    assert (
        len(cases) == 17 and cases == d["pv"]["documents"] and d["documents_completed"]
    )
    assert d["pv"]["benchmark"] == "longbench_v2_32k" and not d["samples"]
    assert cases == [j["case"] for j in d["document_checks"]]
    grouped = {c: [] for c in MID + TAIL}
    for doc in d["document_checks"]:
        case = doc["case"]
        assert doc["input_token_sha256"] == manifest["rows"][case]["sha256"]
        assert doc["graph_replays"] == 127
        verify_shadow_workers(doc["proofs"], d["pv"], check_target=False)
        for worker in doc["proofs"]:
            for m in worker["checks"]:
                grouped[m["context"]].append(((case, worker["rank"], m["layer"]), m))
    result = {"indices": cases}
    for c, batch in grouped.items():
        assert len(batch) == 17 * 96
        res = audit.aggregate(batch)
        res["worst_case_rank_layer"] = res.pop("worst_rank_layer")
        res["fallback_tiles"] = sum(x["rejects"] for _, x in batch)
        res["flag_differences"] = sum(x["flag_diff"] for _, x in batch)
        res["max_row_pct"] = 100 * max(x["max_row"] for _, x in batch)
        heads = [h for _, x in batch for h in x["heads"]]
        assert len(heads) == len(batch) * 16
        res["heads_over_budget"] = sum(h >= 0.01 for h in heads)
        res["max_head_pct"] = 100 * max(heads)
        res["outlying_case_rank_layer_head"] = [
            [*key, h]
            for key, rec in batch
            for h, e in enumerate(rec["heads"])
            if e >= 0.01
        ]
        result[c] = res
    return result


def bf16_speed(bf, pair, engine, *, protection=False):
    """Same-day device and exact token replay, different processes, no paired CI."""
    assert bf["completed"] and bf["physical_devices"] == pair["physical_devices"]
    assert bf["trajectory_sha256"] == pair["trajectory_sha256"]
    audit.setup_check(bf["setup"])
    assert bf["setup"]["input_token_sha256"] == pair["config"]["input_token_sha256"]
    assert bf["setup"]["versions"]["vllm"] == pair["config"]["versions"]["vllm"]
    for key in (
        "tensor_parallel_size",
        "dtype",
        "max_num_batched_tokens",
        "max_num_seqs",
        "block_size",
        "enable_chunked_prefill",
        "enable_prefix_caching",
        "compilation_config",
    ):
        assert bf["setup"]["config"][key] == pair["config"]["config"][key], key
    assert len(bf["fixed"]) == 12 and len(bf["natural"]) == 6
    for row in bf["fixed"]:
        assert row["output_token_sha256"] == bf["trajectory_sha256"]
        workers = row["fixed_decode_workers"]
        assert sorted(w["rank"] for w in workers) == [0, 1]
        assert all(w["replaced"] == 128 for w in workers)
    out = {}
    timing = engine["guard_ms" if protection else "timing_ms"]
    for k in ("prefill_s", "decode_s", "wall_s"):
        baseline = median(x[k] for x in bf["fixed"])
        assert abs(baseline - bf["fixed_median"][k]) < 1.0e-7
        out[k] = {
            "bf16_ms": 1000 * baseline,
            "frozen_x": 1000 * baseline / timing[k]["left"],
            "guard_x" if protection else "pv8_x": 1000 * baseline / timing[k]["right"],
        }
    return out


def repeat_bf16(inputs, measured):
    """A new fixed-trajectory BF16 launch immediately after the protected replay."""
    bf = inputs["outer_base"]
    run = inputs["outer_validation"]
    assert bf["fixed"] != inputs["bf16_time"]["fixed"]
    assert run["samples"] != inputs["outer_timing"]["samples"]
    timing = measured["validation"]["guard_ms"]
    result = bf16_speed(bf, run, measured["validation"], protection=True)
    for key, row in result.items():
        vals = [1000 * x[key] for x in bf["fixed"]]
        row["bf16_range_ms"] = [min(vals), max(vals)]
        row["c8_ms"] = timing[key]["left"]
        row["guard_ms"] = timing[key]["right"]
    return result


def layer_guard(inputs):
    """Offline selection from the first fixed synthetic fixture, no QA labels."""
    layers = sorted(
        {
            sample["layer"]
            for task in ("mid", "tail")
            for sample in inputs[task + "_abl_0"]["records"]
            if max(sample["metrics"]["pv8"]["heads"]) >= 0.01
        }
    )
    assert layers == [0, 1, 42, 43]
    result = {"layers": layers}
    for c in MID + TAIL:
        prefix = "mid" if c in MID else "tail"
        records = []
        for i in range(4):
            for sample in inputs[f"{prefix}_abl_{i}"]["records"]:
                if sample["context"] != c:
                    continue
                name = "inner16" if sample["layer"] in layers else "pv8"
                val = sample["metrics"][name]
                records.append(((i, sample["rank"], sample["layer"]), val))
        assert len(records) == 384
        summary = audit.aggregate(records)
        summary["worst_input_rank_layer"] = summary.pop("worst_rank_layer")
        heads = [h for _, val in records for h in val["heads"]]
        assert len(heads) == 384 * 16
        summary["worst_head_pct"] = max(heads) * 100
        summary["heads_over_budget"] = sum(h >= 0.01 for h in heads)
        summary["flag_mismatches"] = sum(val["flag_diff"] for _, val in records)
        result[str(c)] = summary
    return result


def diagnostic_qa(inputs, mid, tail, schedule):
    """Repeat W8A8, isolate the inner product and test predeclared layers."""
    original, diagnostic = inputs["qa"], inputs["diagnostic_qa"]
    cross_check_model(diagnostic, mid, tail)
    assert diagnostic["pv"]["float_layers"] == schedule["layers"]
    for kind, tag in [("mid", "inner_mid_sha"), ("tail", "inner_sha")]:
        assert diagnostic["pv"][tag] == inputs[kind + "_matched"]["sha256"]["inner16"]
    out = audit.qa_results(inputs["qa_bf"], [diagnostic], inputs["manifest"])
    old = sorted(original["retrieval"], key=lambda r: r["case"])
    new = sorted(diagnostic["retrieval"], key=lambda r: r["case"])
    assert len(old) == len(new) and all(
        x["input_token_sha256"] == y["input_token_sha256"] for x, y in zip(old, new)
    )
    out["same_path_repeat_pp"] = {
        key: audit.qa_comparison([x[key] for x in old], [x[key] for x in new])
        for key in ("frozen", "int8")
    }
    return out


MID24_PINS = (
    "3390f9a93d30249bcd4e83269b51e65b335f32c366de8dc7634337c0f9cd7dd5",
    "0f27c9cbcae59b3978b47206094e253e19c5a76a677ddab8306897515e60c0b1",
)


def four_arms(d, ref, ctx):
    """Same-input comparison of CANN FP16, frozen C8 and both new schedules."""
    spec = d["config"]
    base = "f16" if ctx == 16384 else "s8"
    assert (
        spec["standalone_context"] == ctx and spec["vendor"] and not spec.get("panel")
    )
    assert spec["rounds"] == 48 and spec["names"] == ["pv8", "inner16"]
    assert spec["profile"] == [base, "pv8", "inner16"]
    assert d["sha256"] == ref["sha256"]
    assert d["completed"] and not spec["diagnose"]
    for k in ("center_sha256", "board", "wide", "mid", "overlap", "ranks"):
        assert spec[k] == ref["config"][k]
    result = {"profiles": counters(d), "rank_inputs": {}}
    refs = {"c8": base, "inner16": "inner16", "vendor_fp16": "cann"}
    for rank in ("0", "1"):
        run = d["ranks"][rank]
        fixture = (
            MID24_PINS[int(rank)] if ctx == 24576 else ref["ranks"][rank]["sha256"]
        )
        assert run["sha256"] == fixture
        for name in (base, "inner16", "pv8"):
            y = run["stats"][name]
            assert y["repeat"] and y["l2"] < 0.01
            for case in ("normal", "stress", "boundary"):
                z = run[case][name]
                assert z["reference"] == base and z["rejection_exact"]
                assert not z["flag_diff"] and z["rejects"] == run[case][base]["rejects"]
        row = {
            "fixture": fixture,
            "pv8_vs_c8_pct": 100 * run["stats"]["pv8"]["l2"],
            "inner16_vs_c8_pct": 100 * run["stats"]["inner16"]["l2"],
            "normal_rejections": run["stats"]["pv8"]["rejects"],
        }
        for boundary in ("times", "ready"):
            samples = run[boundary]
            assert set(samples) == set(refs.values()) | {"pv8"}
            assert all(len(v) == spec["rounds"] for v in samples.values())
            row[boundary] = {
                k: audit.latency(samples[n], samples["pv8"]) for k, n in refs.items()
            }
        result["rank_inputs"][rank] = row
    return result


def standalone_cpu(report, checks, context):
    """Independent int8 input quantization and full outputs, by rank fixture."""
    assert report["completed"] and max(report["config"]["contexts"]) == context
    assert len(checks) == 2
    arm = "f16" if report["config"]["wide"] else "s8"
    rows = {}
    for row in checks:
        rank = str(row["rank"])
        assert rank not in rows and rank in {"0", "1"}
        assert row["ctx"] == context and row["rows"] == 8192
        stats = row["metrics"]
        assert all(
            rec["count"] == 16 * 8192 and 0 <= rec["l2"] for rec in stats.values()
        )
        for name in report["config"]["names"]:
            assert stats[name + "/contract"]["l2"] < 0.01
            actual = report["ranks"][rank]["normal"][name]
            assert actual["reference"] == arm
            # A few half-way Q codes can round differently in the CPU check.
            # Keep both measurements and require close agreement, never replace one.
            assert abs(actual["error"]["l2"] - stats[name + "/" + arm]["l2"]) < 1e-4
        rows[rank] = {
            "qcode_differences": row["qcode_mismatches"],
            "values": 16 * 8192 * 128,
            "relative_l2_pct": {name: 100 * rec["l2"] for name, rec in stats.items()},
        }
    return rows


def score_format_test(inputs):
    """Changing the score interface is an independent diagnostic, not the PV pass."""
    d = inputs["wide"]
    mid, tail = inputs["mid"], inputs["tail"]
    assert d["completed"] and d["config"]["wide"] and d["config"]["overlap"]
    assert d["config"]["board"] == tail["config"]["board"]
    assert d["config"]["standalone_context"] == 32768
    assert d["config"]["center_sha256"] == mid["config"]["center_sha256"]
    assert d["sha256"]["pv8"] == mid["sha256"]["pv8"]
    assert d["sha256"]["s8"] == audit.S8 and d["sha256"]["f16"] == audit.F16
    out = {"binary": d["sha256"], "profiles": counters(d)}
    for rank in ("0", "1"):
        record = d["ranks"][rank]
        assert record["sha256"] == tail["ranks"][rank]["sha256"]
        assert set(record["times"]) == {"s8", "f16", "cann", "pv8"}
        assert all(len(row) == 48 for row in record["times"].values())
        assert all(record["stats"][n]["repeat"] for n in ("f16", "s8", "pv8"))
        for case in ("normal", "stress", "boundary"):
            rec = record[case]["pv8"]
            assert rec["reference"] == "f16"
            assert not rec["flag_diff"] and rec["rejection_exact"]
            assert rec["error"]["l2"] < 0.01
        out[rank] = {
            "frozen_wide_vs_frozen_narrow_pct": 100 * record["stats"]["f16"]["l2"],
            "mixed_wide_vs_frozen_narrow_pct": 100 * record["stats"]["pv8"]["l2"],
            "mixed_wide_vs_frozen_wide_pct": 100
            * record["normal"]["pv8"]["error"]["l2"],
            "times": {
                mode: audit.latency(record["times"][mode], record["times"]["pv8"])
                for mode in ("s8", "f16", "cann")
            },
        }
    if "wide_checks" in inputs:
        out["cpu"] = standalone_cpu(d, inputs["wide_checks"], 32768)
    return out


def score_pair(inputs):
    """2 x 2 score handoff and PV schedule on exactly the same two rank fixtures."""
    mid, tail, trial = (inputs[name] for name in ("mid", "tail", "score_pair"))
    cfg = trial["config"]
    assert trial["completed"] and cfg["score_pair"]
    assert cfg["wide"] and cfg["overlap"] and cfg["vendor"]
    assert cfg["standalone_context"] == 32768 and not cfg["diagnose"]
    assert cfg["board"] == tail["config"]["board"]
    assert cfg["center_sha256"] == mid["config"]["center_sha256"]
    assert cfg["rounds"] == 48 and cfg["names"] == ["pv8", "narrow"]
    assert trial["sha256"]["narrow"] == tail["sha256"]["pv8"]
    assert trial["sha256"]["pv8"] == mid["sha256"]["pv8"]
    assert trial["sha256"]["s8"] == audit.S8
    assert trial["sha256"]["f16"] == audit.F16
    out = {"profiles": counters(trial), "binary": trial["sha256"]}
    for rank in ("0", "1"):
        y = trial["ranks"][rank]
        assert y["sha256"] == tail["ranks"][rank]["sha256"]
        result = {}
        for arm, ref, replay in (
            ("narrow", "s8", tail),
            ("pv8", "f16", inputs["wide"]),
        ):
            assert y["stats"][arm]["repeat"] and y["stats"][ref]["repeat"]
            for case in ("normal", "stress", "boundary"):
                z = y[case][arm]
                assert z["reference"] == ref and z["rejection_exact"]
                assert not z["flag_diff"] and z["rejects"] == y[case][ref]["rejects"]
                assert 0 <= z["error"]["l2"] < 0.01
            norm = y["normal"][arm]["error"]["l2"]
            assert (
                abs(norm - replay["ranks"][rank]["normal"]["pv8"]["error"]["l2"]) < 1e-6
            )
            result[arm + "_vs_" + ref + "_pct"] = 100 * norm
        for field in ("ready", "times"):
            v = y[field]
            assert set(v) == {"cann", "f16", "s8", "pv8", "narrow"}
            assert all(len(arr) == 48 for arr in v.values())
            result[field] = {
                left + "_to_" + right: audit.latency(v[left], v[right])
                for left, right in (
                    ("s8", "narrow"),
                    ("f16", "pv8"),
                    ("s8", "f16"),
                    ("narrow", "pv8"),
                    ("cann", "pv8"),
                )
            }
        out[rank] = result
    return out


def gate_audit(inputs, key="gate_check"):
    """Independent untimed probe for the surrounding fused MLP, not a PV score."""
    d = inputs[key]
    advance = key == "advance_gate"
    mid = inputs["advance_16384" if advance else "mid"]
    tail = inputs["advance_32768" if advance else "tail"]
    cross_check_model(d, mid, tail)
    assert d["gate_check_completed"] and d["shadow_only"] and d["pv"]["gate_check"]
    assert not d["samples"] and not d["warmups"]
    arms = ("frozen", "inner16", "int8", "guard")
    assert set(d["gate_dispatch"]) == set(arms)
    assert d["pv"]["float_layers"] == [0, 1, 42, 43]
    assert (
        d["pv"]["inner_sha"]
        == (tail if advance else inputs["tail_matched"])["sha256"]["inner16"]
    )
    assert (
        d["pv"]["inner_mid_sha"]
        == (mid if advance else inputs["mid_matched"])["sha256"]["inner16"]
    )
    ref = d["full_tail_reference"]
    out = audit.swiglu_checks(ref, arms)
    for name in arms:
        trace = d["gate_dispatch"][name]
        assert trace["replays"] == 127
        assert sorted(w["rank"] for w in trace["workers"]) == [0, 1]
        for worker in trace["workers"]:
            assert worker["mode"] == name
            sites = set() if name == "frozen" else audit.SITES
            assert len(worker["hits"]) == len(sites)
            assert {(l, c) for l, c, _ in worker["hits"]} == sites
            for l, ctx, binary in worker["hits"]:
                floating = name == "inner16" or (
                    name == "guard" and l in d["pv"]["float_layers"]
                )
                key = ("inner_" if floating else "") + (
                    "mid_sha" if ctx == 16384 else "sha"
                )
                assert binary == d["pv"][key]
        wide = [sample for w in ref[name] for sample in w["full_checks"]]
        assert len(wide) == 4 and all(
            0 <= row["fixpipe_order_l2"] < 0.01 for row in wide
        )
        if advance:
            tails = []
            for worker in ref[name]:
                samples = {s["layer"]: s for s in worker["checks"]}
                for x in worker["full_checks"]:
                    scan = x["shift_audit"]
                    sample = samples[x["layer"]]
                    assert scan["n"] == x["rows"] == 262144
                    assert scan["rows"] == sorted(set(scan["rows"]))
                    assert scan["rows"][0] == 0 and scan["rows"][-1] == x["rows"] - 1
                    assert len(scan["rows"]) == sample["rows"] <= 12
                    assert abs(scan["selected"] - sample["fixpipe_order_l2"]) < 1e-6
                    assert 0 <= scan["over"] <= x["rows"]
                    assert 0 <= scan["median"] <= scan["worst"]
                    tails.append(
                        {
                            "rank": worker["rank"],
                            "layer": x["layer"],
                            "n": scan["n"],
                            "sampled_rows": len(scan["rows"]),
                            "full_pct": 100 * x["fixpipe_order_l2"],
                            "sample_pct": 100 * scan["selected"],
                            "max_pct": 100 * scan["worst"],
                            "shift_median_pct": 100 * scan["median"],
                            "n_ge_one": scan["over"],
                            "share_ge_one_pct": 100 * scan["over"] / scan["n"],
                        }
                    )
            out[name]["sensitivity"] = tails
        out[name].update(
            max_fixpipe_full_pct=100 * max(row["fixpipe_order_l2"] for row in wide),
            max_code_delta=max(row["fixpipe_code_peak"] for row in wide),
            code_mismatch_pct=100
            * sum(row["fixpipe_code_diff"] for row in wide)
            / sum(row["values"] for row in wide),
        )
    return out


def wide_panel(inputs):
    """Do not use error to a second QK format as if this were PV-only error."""
    blocks = [inputs[f"wide_panel_{i}"] for i in range(4)]
    endpoints = inputs["mid"], inputs["tail"]
    bins = {
        "s8": audit.S8,
        "f16": audit.F16,
        "pv8": endpoints[0]["sha256"]["pv8"],
        "inner16": inputs["mid_matched"]["sha256"]["inner16"],
    }
    indexed = {}
    out = {"binary": bins}
    for i, d in enumerate(blocks):
        cfg = d["config"]
        assert d["completed"] and cfg["wide"] and cfg["overlap"] and not cfg["mid"]
        assert d["sha256"] == bins and cfg["board"] == endpoints[1]["config"]["board"]
        assert cfg["center_sha256"] == endpoints[1]["config"]["center_sha256"]
        assert cfg["panel"] == inputs[f"tail_panel_{i}"]["config"]["panel"]
        assert len(d["records"]) == 192 and cfg["contexts"] == list(TAIL)
        for item in d["records"]:
            idx = (i, item["rank"], item["layer"], item["context"])
            assert idx not in indexed and item["bitwise"]
            for arm in ("f16", "inner16", "pv8"):
                e = item["metrics"][arm]
                assert e["common_fallback_exact"] and e["matched_exact"]
                assert e["frozen_rejects"] == item["metrics"]["f16"]["frozen_rejects"]
            indexed[idx] = item
    for c in TAIL:
        keys = [(i, r, l, c) for i in range(4) for r in range(2) for l in range(48)]
        out[c] = {}
        for arm in ("f16", "inner16", "pv8"):
            vals = [(k, indexed[k]["metrics"][arm]) for k in keys]
            rec = audit.aggregate(vals)
            rec["worst_input_rank_layer_kv"] = rec.pop("worst_rank_layer")
            rec["vs_f16_flag_changes"] = sum(row["matched_diff"] for k, row in vals)
            rec["vs_s8_flag_changes"] = sum(row["flag_diff"] for k, row in vals)
            rec["vs_s8_route_changes"] = sum(row["route_diff"] for k, row in vals)
            out[c][arm + "_vs_s8"] = rec
    if "wide_torch" in inputs:
        rows = inputs["wide_torch"]
        assert len(rows) == 192 and blocks[0]["config"]["export_all"]
        check = audit.reference(rows)
        assert set(check) == set(TAIL)
        for row in rows:
            assert row["wide"] and row["binary"] == bins["pv8"]
            k = (0, row["rank"], row["layer"], row["context"])
            old = indexed[k]["metrics"]["pv8"]
            assert abs(row["vs_c8"]["l2"] - old["l2"]) < 1e-6
            assert (
                row["route_diff"] == old["route_diff"] and row["contract"]["l2"] < 0.01
            )
        for c in TAIL:
            sub = [x for x in rows if x["context"] == c]
            for k in ("vs_matched", "archive_full", "matched_full", "full", "qk_only"):
                check[c][k] = audit.aggregate(
                    [((x["rank"], x["layer"]), x[k]) for x in sub]
                )
        out["torch"] = check
    return out


def guarded_panel(inputs, typ, layers):
    """Full CPU checks of each selected kernel, including the 4 protected layers."""
    capture = inputs[typ + "_guard_panel"]
    source = inputs[typ + "_panel_0"]
    four = inputs[typ + "_matched"]
    check_arms(capture, inputs[typ])
    cfg = capture["config"]
    assert cfg["panel"] == source["config"]["panel"] and cfg["export_all"]
    assert capture["sha256"] == four["sha256"]
    assert cfg["names"] == ["pv8", "inner16"] and cfg["wide"] == cfg["mid"]
    assert set(audit.panel(capture)) == set(cfg["contexts"])
    base = {
        (v["rank"], v["layer"], v["context"]): v
        for v in inputs[typ + "_abl_0"]["records"]
    }
    observed = {}
    for v in capture["records"]:
        k = (v["rank"], v["layer"], v["context"])
        assert k not in observed
        for t in ("pv8", "inner16"):
            val = v["metrics"][t]
            assert val["common_fallback_exact"] and val["matched_exact"]
            assert (
                not val["flag_diff"]
                and not val["route_diff"]
                and not val["matched_diff"]
            )
            assert val["l2"] == base[k]["metrics"][t]["l2"]
        observed[k] = v
    return summarize_selected(inputs[typ + "_guard_torch"], observed, capture, layers)


def summarize_selected(rows, observed, capture, layers, mixed="pv8"):
    cfg = capture["config"]
    assert len(rows) == len(observed)
    keys = set()
    for v in rows:
        k = (v["rank"], v["layer"], v["context"])
        assert k not in keys and v["rows"] == 8192 and v["heads"] == 16
        keys.add(k)
        arm = "inner16" if k[1] in layers else mixed
        assert v["arm"] == arm and v["binary"] == capture["sha256"][arm]
        assert v["wide"] == cfg["wide"] and v["route_diff"] == 0
        assert v["contract"]["l2"] < 0.01 and v["vs_c8"]["l2"] < 0.01
        assert abs(v["vs_c8"]["l2"] - observed[k]["metrics"][arm]["l2"]) < 1e-6
    assert keys == set(observed)
    result = {}
    for c in cfg["contexts"]:
        summary = {}
        data = [v for v in rows if v["context"] == c]
        assert len(data) == 96 and sum(v["arm"] == "inner16" for v in data) == 2 * len(
            layers
        )
        for key in (
            "contract",
            "vs_c8",
            "row255_vs_c8",
            "full",
            "fixed",
            "archive_full",
            "qk_only",
        ):
            summary[key] = audit.aggregate(
                [((v["rank"], v["layer"]), v[key]) for v in data]
            )
        for key in (mixed, "inner16"):
            subset = [v for v in data if v["arm"] == key]
            for metric in ("contract", "vs_c8", "row255_vs_c8"):
                summary[key + "_" + metric] = audit.aggregate(
                    [((v["rank"], v["layer"]), v[metric]) for v in subset]
                )
            # Track improvements at the very same locus as the largest
            # single-row-scale ablation error, without pooling protected layers.
            worst = max(subset, key=lambda v: v["row255_vs_c8"]["l2"])
            summary[key + "_same_site"] = {
                "rank": worst["rank"],
                "layer": worst["layer"],
                "row255_pct": 100.0 * worst["row255_vs_c8"]["l2"],
                "vs_c8_pct": 100.0 * worst["vs_c8"]["l2"],
                "contract_pct": 100.0 * worst["contract"]["l2"],
            }
        result[c] = summary
    return result


def score_transfer(inputs, name):
    """Changing the QK contract does not count towards the main C8 threshold."""
    d = inputs[name]
    mid, tail = inputs["mid"], inputs["tail"]
    cross_check_model(d, mid, tail)
    cfg = d["pv"]
    assert cfg["score_grid"] and not cfg["wide"] and cfg["control_sha"] == audit.F16
    assert cfg["sha"] == inputs["score_pair"]["sha256"]["narrow"]
    assert cfg["mid_sha"] == inputs["score_pair"]["sha256"]["pv8"]
    result = {"wide_input_shadow": {}}
    for c in TAIL:
        block = [
            ((w["rank"], v["layer"]), v["wide_control"])
            for w in d["pv_shadow"]
            for v in w["checks"]
            if v["context"] == c
        ]
        assert len(block) == 96
        assert all(v["sha"] == [audit.F16, cfg["mid_sha"]] for k, v in block)
        summary = audit.aggregate(block)
        summary["different_reject_bits"] = sum(v["flag_diff"] for k, v in block)
        summary["rejection_mismatches"] = sum(
            not v["rejection_exact"] for k, v in block
        )
        summary["max_score_change_pct"] = 100 * max(
            v["score_delta_l2"] for k, v in block
        )
        summary["changed_bits_from_changing_qk"] = sum(
            v["score_flag_diff"] for k, v in block
        )
        result["wide_input_shadow"][c] = summary
    if name == "score_grid":
        assert d["trajectory_sha256"] == inputs["timing"]["trajectory_sha256"]
        assert (
            d["config"]["input_token_sha256"]
            == inputs["timing"]["config"]["input_token_sha256"]
        )
        result["performance"] = audit.model(d, tail, mid)
    elif name == "score_text":
        result["text"] = audit.text_results(
            inputs["text_bf16"], d, inputs["text_manifest"]
        )
    elif name == "score_qa":
        result["qa"] = audit.qa_results(inputs["qa_bf"], [d], inputs["manifest"])
    else:
        raise ValueError(name)
    return result


def advance_contract(d, ref):
    spec = d["config"]
    assert d["completed"] and spec["advance_tiles"] and not spec["diagnose"]
    assert spec["names"] == ["pv8", "inner16", "prior8", "prior16"]
    for field in ("board", "center_sha256", "overlap", "wide", "mid", "ranks"):
        assert spec[field] == ref["config"][field]
    base = "f16" if spec["mid"] else "s8"
    assert d["sha256"][base] == ref["sha256"][base]
    for now, old in (("pv8", "prior8"), ("inner16", "prior16")):
        assert d["sha256"][old] == ref["sha256"][now] != d["sha256"][now]
    assert len(set(d["sha256"].values())) == len(d["sha256"])
    return base


def advance_segment(d, ref, ctx):
    """Balanced graph speed, real input, unchanged rejection decisions and exact output."""
    spec = d["config"]
    base = advance_contract(d, ref)
    assert spec["standalone_context"] == ctx and not spec.get("panel")
    assert spec["vendor"] and spec["rounds"] == 48
    assert spec["profile"] == [base] + spec["names"]
    result = {"profiles": counters(d), "rank_inputs": {}, "binaries": d["sha256"]}
    refs = {"c8": base, "inner16": "inner16", "vendor_fp16": "cann", "v2": "prior8"}
    for rank in ("0", "1"):
        run = d["ranks"][rank]
        previous = ref["ranks"][rank]
        assert run["sha256"] == previous["sha256"]
        for name in (base, *spec["names"]):
            stats = run["stats"][name]
            assert stats["repeat"] and stats["l2"] < 0.01
            for case in ("normal", "stress", "boundary"):
                z = run[case][name]
                assert z["reference"] == base and z["rejection_exact"]
                assert not z["flag_diff"] and z["rejects"] == run[case][base]["rejects"]
                if name in ("pv8", "inner16"):
                    assert stats["same_v2"] and z["same_v2"]
                    assert abs(stats["l2"] - previous["stats"][name]["l2"]) < 1e-6
        row = {
            "pv8_vs_c8_pct": 100 * run["stats"]["pv8"]["l2"],
            "normal_stress_boundary_exact": True,
        }
        for boundary in ("times", "ready"):
            times = run[boundary]
            assert set(times) == set(spec["names"]) | {base, "cann"}
            assert all(len(v) == spec["rounds"] for v in times.values())
            row[boundary] = {
                k: audit.latency(times[n], times["pv8"]) for k, n in refs.items()
            }
            row[boundary]["all_fp16_change"] = audit.latency(
                times["prior16"], times["inner16"]
            )
        result["rank_inputs"][rank] = row
    return result


def advance_panel(inputs, typ, layers):
    """Same input and selected arms as v2. Validate raw tensor bytes and flags before reuse."""
    ctxs = MID if typ == "mid" else TAIL
    indices = {ctx: [] for ctx in ctxs}
    shas = None
    count = 0
    for i in range(4):
        d = inputs[f"advance_{typ}_{i}"]
        ref = inputs[f"{typ}_abl_{i}"]
        advance_contract(d, ref)
        assert d["config"]["panel"] == ref["config"]["panel"]
        if shas is None:
            shas = d["sha256"]
        assert d["sha256"] == shas
        assert set(audit.panel(d)) == set(ctxs)
        previous = {
            (r["context"], r["rank"], r["layer"]): r["metrics"] for r in ref["records"]
        }
        for row in d["records"]:
            ctx, rank, layer = row["context"], row["rank"], row["layer"]
            assert row["bitwise"]
            for name in ("pv8", "inner16"):
                v = row["metrics"][name]
                assert v["same_v2"] and v["flag_diff"] == v["matched_diff"] == 0
                assert v["matched_exact"] and v["common_fallback_exact"]
                old = previous[(ctx, rank, layer)][name]
                for field in ("l2", "sq_norm", "sq_error"):
                    assert abs(v[field] - old[field]) <= 1e-6 * (abs(old[field]) + 1e-8)
                count += 1
            selected = "inner16" if layer in layers else "pv8"
            indices[ctx].append(((i, rank, layer), row["metrics"][selected]))
    out = {"exact_comparisons": count, "binaries": shas, "guard": {}}
    if f"advance_{max(ctxs)}" in inputs:
        assert shas == inputs[f"advance_{max(ctxs)}"]["sha256"]
    for ctx, entries in indices.items():
        agg = audit.aggregate(entries)
        assert agg["n"] == 384 and not agg["over_budget"]
        agg["worst_head_pct"] = max(max(v["heads"]) for _, v in entries) * 100
        agg["worst_row_pct"] = max(v["max_row"] for _, v in entries) * 100
        out["guard"][str(ctx)] = agg
    return out


def real_capture(inputs):
    from longbench import DATA, TEMPLATE

    record = inputs["real_capture"]
    manifest = inputs["manifest"]
    assert manifest["data"] == DATA and manifest["template"] == TEMPLATE
    digest, idx = min((r["sha256"], i) for i, r in enumerate(manifest["rows"]))
    cross_check_model(record, inputs["mid_matched"], inputs["tail_matched"])
    cfg = record["pv"]
    assert cfg["panel_prompt"] == digest == record["config"]["input_token_sha256"]
    assert (
        cfg["panel_case"] == idx
        and record["config"]["input_kind"] == "longbench-32k-panel"
    )
    assert all(cfg[k] for k in ("capture", "raw", "float_qk", "all_q", "transfer"))
    assert (
        record["calibration_input_sha256"]
        == inputs["timing"]["config"]["input_token_sha256"]
        != digest
    )
    assert record["shadow_only"] and not record["samples"]
    return {"case": idx, "input": digest, "domain": manifest["rows"][idx]["domain"]}


def real_reference(inputs, typ, layers, source="real_"):
    capture = inputs[f"real_{typ}_panel"]
    reference = inputs["advance_16384" if typ == "mid" else "advance_32768"]
    cfg = capture["config"]
    assert cfg["advance_tiles"] and cfg["export_all"] and cfg["panel"]
    assert capture["sha256"] == reference["sha256"]
    assert (
        set(audit.panel(capture))
        == set(cfg["contexts"])
        == set(MID if typ == "mid" else TAIL)
    )
    original = {
        (w["rank"], row["layer"], row["context"]): row
        for w in inputs["real_capture"]["pv_shadow"]
        for row in w["checks"]
    }
    observed = {}
    for row in capture["records"]:
        k = row["rank"], row["layer"], row["context"]
        assert k not in observed and row["bitwise"]
        for name in ("pv8", "inner16"):
            x = row["metrics"][name]
            assert x["same_v2"] and not x["flag_diff"] and x["common_fallback_exact"]
        for field in ("sq_norm", "sq_error", "l2"):
            assert (
                abs(row["metrics"]["pv8"][field] - original[k][field])
                <= 1e-5 * abs(original[k][field]) + 1e-9
            )
        observed[k] = row
    return summarize_selected(
        inputs[source + typ + "_torch"], observed, capture, layers
    )


def fixed_replay(inputs, key, variant=None, *, schedule=None):
    """Never use the fixed-gain speed probe as the accuracy reference."""
    import guard_policy

    prefix = variant + "_" if variant else ""
    if schedule is not None:
        import schedule_peer

        assert variant == "orbit"
        label = {"peer": "scheduled", "boost": "edge"}[schedule]
        trial = inputs[label + "_" + key]
        base = inputs[schedule + "_32768"]
        schedule_peer.fixed_pair(trial, base, inputs[prefix + key])
    else:
        trial = inputs[prefix + key]
        base = inputs[(prefix or "advance_") + "32768"]
    archive = archived_deep_control(base)
    cfg = trial["config"]
    if variant:
        import phase_pages

        phase_pages.validate(cfg)
        assert cfg["thresholds"] == variant
        for attr in (
            "thresholds",
            "threshold_source",
            "threshold_sha256",
            "page_source",
        ):
            assert cfg[attr] == base["config"][attr]
    deep = archive["binary_sha256"]["paged_int8_pv"]
    assert cfg["fixed_control"] == deep and cfg["advance_tiles"]
    assert cfg["contexts"] == [32768] and not cfg["wide"] and not cfg["mid"]
    assert cfg["names"] == ["pv8", "inner16", "prior8", "prior16", "deep"]
    assert trial["completed"] and cfg["board"] == base["config"]["board"]
    assert cfg["center_sha256"] == base["config"]["center_sha256"]
    # The timed page campaign additionally holds three comparison tables.
    # Only its main path, two v2 checks and FP16 PV are used here.
    hashes = base["sha256"].copy()
    if variant:
        for label in base["config"].get("phase_controls", {}):
            hashes.pop(label)
    assert trial["sha256"] == {**hashes, "deep": deep}
    if key == "fixed_timing":
        assert cfg["standalone_context"] == 32768 and cfg["rounds"] == 48
        assert cfg["vendor"] and cfg["ready"]
        result = {"profiles": counters(trial)}
        for rank in ("0", "1"):
            data = trial["ranks"][rank]
            assert data["sha256"] == archive[rank]["fixture"]
            stats = data["stats"]
            assert all(x["repeat"] for x in stats.values())
            assert stats["pv8"]["same_v2"] and stats["inner16"]["same_v2"]
            for a in ("deep", "pv8"):
                assert data["normal"][a]["reference"] == "s8"
                assert stats[a]["rejects"] == data["normal"][a]["flag_diff"] == 0
                assert data["normal"][a]["error"]["l2"] == stats[a]["l2"]
            old, new = [stats[a]["cpu_fp64"] * 100 for a in ("deep", "pv8")]
            assert (
                abs(
                    stats["deep"]["device_norm"] * 100
                    - archive[rank]["fixed_vs_c8_pct"]
                )
                < 0.0001
            )
            assert (
                abs(stats["pv8"]["l2"] * 100 - archive[rank]["protected_vs_c8_pct"])
                < 0.0001
            )
            result[rank] = {
                "old_pct": old,
                "mixed_pct": new,
                "reduction_pct": {
                    k: {v: 100 * stats[k][v] for v in ("l2", "cpu_fp64", "device_norm")}
                    for k in ("deep", "pv8", "inner16")
                },
            }
            for boundary in ("times", "ready"):
                t = data[boundary]
                assert set(t) == set(trial["sha256"]) | {"cann"}
                assert all(len(x) == cfg["rounds"] for x in t.values())
                result[rank][boundary] = {
                    n: audit.latency(t[n], t["pv8"])
                    for n in ("cann", "s8", "deep", "inner16")
                }
        return result

    assert key == "fixed_real" and not cfg["vendor"] and cfg["panel_rounds"] == 6
    ref = inputs[prefix + "real_tail_panel"]
    assert cfg["panel"] == ref["config"]["panel"]
    source = {
        (r["rank"], r["layer"]): r for r in ref["records"] if r["context"] == 32768
    }
    rows = trial["records"]
    points = {(r["rank"], r["layer"]) for r in rows}
    assert len(rows) == 96 and points == set(source) == {
        (r, l) for r in (0, 1) for l in range(48)
    }
    for row in rows:
        assert row["bitwise"] and row["context"] == 32768
        k = row["rank"], row["layer"]
        for mode in ("pv8", "inner16"):
            m = row["metrics"][mode]
            assert m["same_v2"] and not m["flag_diff"]
            assert m["l2"] == source[k]["metrics"][mode]["l2"]
        t = row["panel_ms"]
        assert set(t) == set(trial["sha256"])
        assert all(len(x) == 6 and min(x) > 0 for x in t.values())

    out = {}
    for group in ("mixed_layers", "eight_policy", "all_mixed"):
        subset = [
            r
            for r in rows
            if group != "mixed_layers" or r["layer"] not in guard_policy.OUTER_EIGHT
        ]

        def select(r, g=group):
            return (
                "inner16"
                if g == "eight_policy" and r["layer"] in guard_policy.OUTER_EIGHT
                else "pv8"
            )

        def detail(r, n):
            return r["metrics"][n if n == "deep" else select(r)]

        def times(n, subset=subset):
            return [
                median(row["panel_ms"][select(row) if n == "choice" else n])
                for row in subset
            ]

        entry = out[group] = {"n": len(subset)}
        for mode in ("deep", "choice"):
            values = [((r["rank"], r["layer"]), detail(r, mode)) for r in subset]
            entry[mode] = audit.aggregate(values)
            entry[mode]["changed_flags"] = sum(v["flag_diff"] for _, v in values)
        entry["error_decreased"] = sum(
            detail(r, "choice")["l2"] < detail(r, "deep")["l2"] for r in subset
        )
        for n in ("s8", "deep", "inner16"):
            entry[n + "_vs_choice_ms"] = audit.latency(times(n), times("choice"))
        entry["sum_layer_ms"] = {
            str(rank): {
                mode: sum(
                    v for v, row in zip(times(mode), subset) if row["rank"] == rank
                )
                for mode in ("s8", "deep", "inner16", "choice")
            }
            for rank in (0, 1)
        }
    return out


def repeat_boundary(inputs):
    """Isolate one repeated prompt. Its activations can differ from the first occurrence."""
    d = inputs["boundary_case"]
    check = inputs["boundary_mass"]
    cross_check_model(d, inputs["advance_16384"], inputs["advance_32768"])
    expected = inputs["manifest"]["rows"][76]["sha256"]
    assert d["pv"]["panel_case"] == 76 and d["pv"]["capture"]
    assert (
        d["pv"]["panel_prompt"]
        == check["input"]
        == d["config"]["input_token_sha256"]
        == expected
    )
    assert (
        d["calibration_input_sha256"]
        == inputs["timing"]["config"]["input_token_sha256"]
    )
    assert not d["samples"] and d["shadow_only"]
    rows = {
        (w["rank"], x["layer"], x["context"]): x
        for w in d["pv_shadow"]
        for x in w["checks"]
    }
    assert len(rows) == 288
    target = rows[(1, 2, 32768)]
    obs = check["observed"]
    assert all(obs[k] == target[k] for k in ("l2", "flag_diff", "rejects"))
    m = check["modeled"]
    assert m["rows"] == 8192 * 16
    assert m["mixed_rejections"] == m["legacy_rejections"] == obs["rejects"]
    assert not m["changed_tiles"] and not obs["flag_diff"]
    return {
        "case": 76,
        "rank": 1,
        "layer": 2,
        "context": 32768,
        "new_capture": check,
        "max_l2_pct": 100 * max(x["l2"] for x in rows.values()),
        "flags_different": sum(x["flag_diff"] for x in rows.values()),
    }


def advance_runs(inputs, result, extended=False, variant=None):
    import guard_policy

    prefix = "outer_" if extended else "advance_"
    if variant:
        import phase_audit
        import phase_pages

        assert extended and variant in phase_pages.CHOICES[1:]
        prefix = variant + "_"
    torch_key = "outer_" if extended else "real_"
    response = {"layers": list(guard_policy.select(extended))}
    mixed_layers = 48 - len(response["layers"])
    response["int8_pairs_pct"] = {
        str(key): v["pct"] * mixed_layers / 48 for key, v in logical_coverage().items()
    }
    if variant:
        for ctx in MID + TAIL:
            if f"{variant}_{ctx}" in inputs:
                response[str(ctx)] = phase_audit.op(
                    inputs[f"{variant}_{ctx}"], inputs[f"advance_{ctx}"], variant, ctx
                )
        for fixture, key in [("real_capture", "real")] + [
            (f"phase_grid_{i}", f"grid{i}") for i in range(3)
        ]:
            for kind in ("mid", "tail"):
                tag = prefix + key + "_" + kind
                if tag + "_panel" in inputs:
                    response[tag] = phase_audit.proof_panel(
                        inputs, tag, variant, kind, fixture
                    )
    for ctx in () if extended else MID + TAIL:
        name = f"advance_{ctx}"
        if name in inputs:
            response[str(ctx)] = advance_segment(
                inputs[name], inputs[f"segment_{ctx}"], ctx
            )
    layers = response["layers"]
    if not extended:
        assert layers == result["layer_guard_offline"]["layers"]
    for typ in ("mid", "tail"):
        if not variant and f"advance_{typ}_3" in inputs:
            response[typ + "_panel"] = advance_panel(inputs, typ, layers)
    if not variant and "real_capture" in inputs:
        response["real_input"] = real_capture(inputs)
        for typ in ("mid", "tail"):
            if f"{torch_key}{typ}_torch" in inputs:
                response.setdefault("real_torch", {}).update(
                    real_reference(inputs, typ, layers, torch_key)
                )
    if extended and not variant:
        for typ in ("mid", "tail"):
            key = f"outer_{typ}_delta"
            if key in inputs:
                import pv_delta

                response.setdefault("pv_delta", {}).update(
                    pv_delta.summary(inputs[key], inputs[f"real_{typ}_panel"])
                )
    for name in (
        "timing",
        "validation",
        "choice",
        "layer_qa",
        "layer_text",
        "layer_recall",
        "guard_grid",
        "host_diagnostic",
        "segment_diagnostic",
        "source_documents",
        "paired_documents",
        "candidate_documents",
        "retrieval_documents",
        "format_documents",
        "qa",
        "recall",
        "documents",
        "text",
    ):
        if prefix + name not in inputs:
            continue
        d = inputs[prefix + name]
        assert "vector_trial" not in d["pv"]
        # The rotate control deliberately uses the unchanged v3 object with
        # new bytes in the padding of the value-scale tensor. No new binary.
        fixed_control = variant == "rotate" and name == "format_documents"
        source_name = "advance" if fixed_control else variant or "advance"
        mid, tail = (inputs[f"{source_name}_{c}"] for c in (16384, 32768))
        if variant:
            phase_pages.validate(d["pv"])
            assert d["pv"]["thresholds"] == variant
            for src in (mid, tail):
                if fixed_control:
                    assert (
                        src["config"]["advance_tiles"]
                        and "thresholds" not in src["config"]
                    )
                    assert (
                        d["pv"]["threshold_sha256"]
                        == inputs["phase_grid_0"]["pv"]["phase_grid"][variant]
                    )
                    continue
                for flag in (
                    "thresholds",
                    "threshold_sha256",
                    "threshold_source",
                    "page_source",
                ):
                    assert d["pv"][flag] == src["config"][flag]
        else:
            assert "thresholds" not in d["pv"]
        cross_check_model(d, mid, tail)
        assert guard_policy.checked(d["pv"]) == layers
        for tag, ref in (("inner_mid_sha", mid), ("inner_sha", tail)):
            assert d["pv"][tag] == ref["sha256"]["inner16"]
        assert bool(d["pv"].get("candidate_states")) == (name == "candidate_documents")
        assert bool(d["pv"].get("guard_grid")) == (
            name.startswith("layer_") or name == "guard_grid"
        )
        if name in (
            "timing",
            "validation",
            "guard_grid",
            "host_diagnostic",
            "segment_diagnostic",
        ):
            assert bool(d["pv"].get("observe_segments")) == (
                name == "segment_diagnostic"
            )
            if name == "segment_diagnostic":
                import segment_probe

                response["segments"] = segment_probe.report(d)
            assert bool(d["pv"].get("observe_decode")) == (name == "host_diagnostic")
            if name == "host_diagnostic":
                import host_observe

                response["thread_intervals"] = host_observe.report(d)
            reference = inputs["four_way"]
            assert d["physical_devices"] == reference["physical_devices"]
            assert d["trajectory_sha256"] == reference["trajectory_sha256"]
            assert (
                d["config"]["input_token_sha256"]
                == reference["config"]["input_token_sha256"]
            )
            response[name] = audit.model(d, tail, mid)
            for attr in ("qkv", "gate_impl_and_candidate"):
                assert response[name][attr] == result["engine"][attr]
        elif name == "choice":
            import choice_probe

            assert extended
            response[name] = choice_probe.summary(
                inputs["choice_bf"], d, inputs["manifest"]
            )
        elif name in ("qa", "layer_qa"):
            assert not d["pv"].get("choice_probe")
            response[name] = audit.qa_results(inputs["qa_bf"], [d], inputs["manifest"])
        elif name in ("recall", "layer_recall"):
            response[name] = audit.retrieval(inputs["recall_bf"], [d])
        elif name == "candidate_documents":
            import document_proof
            import layer_spread

            assert extended and d["pv"]["shadow_guard"] and d["pv"]["candidate_states"]
            response[name] = document_proof.summary(d, inputs["manifest"])
            if prefix + "candidate_layers" in inputs:
                response["candidate_spread"] = layer_spread.verify(
                    inputs[prefix + "candidate_layers"], d, response[name]
                )
        elif name == "paired_documents":
            import document_proof
            import layer_spread

            assert extended and d["pv"]["shadow_guard"] and d["pv"]["pair_protection"]
            response[name] = document_proof.summary(d, inputs["manifest"])
            if prefix + "paired_layers" in inputs:
                response["paired_spread"] = layer_spread.verify(
                    inputs[prefix + "paired_layers"], d, response[name]
                )
        elif name in ("retrieval_documents", "source_documents", "format_documents"):
            import document_proof
            import layer_spread

            audit_set = name.split("_")[0]
            assert (
                extended
                and d["pv"]["shadow_guard"]
                and d["pv"]["audit_set"] == audit_set
            )
            source = inputs[
                {
                    "retrieval": "recall_bf",
                    "source": "text_manifest",
                    "format": "phase_manifest",
                }[audit_set]
            ]
            if audit_set == "format":
                from phase_audit import split_widths

                response["by_width"] = split_widths(d)
            if audit_set == "retrieval":
                from phase_audit import split_templates

                response["by_template"] = split_templates(d)
            response[name] = document_proof.summary(d, source)
            key = prefix + audit_set + "_layers"
            if key in inputs:
                response[audit_set + "_spread"] = layer_spread.verify(
                    inputs[key], d, response[name]
                )
        elif name == "documents":
            assert d["pv"]["shadow_guard"] and not d["pv"].get("audit_set")
            if d["pv"].get("all_documents"):
                import document_proof

                response[name] = document_proof.summary(d, inputs["manifest"])
            else:
                response[name] = document_accuracy(d, inputs["manifest"])
        elif name in ("text", "layer_text"):
            response[name] = audit.text_results(
                inputs["text_bf16"], d, inputs["text_manifest"]
            )
    if not extended and "boundary_mass" in inputs:
        response["boundary_repeat"] = repeat_boundary(inputs)
    if not extended and "advance_gate" in inputs:
        response["gate_check"] = gate_audit(inputs, "advance_gate")
    if prefix + "layers" in inputs:
        import layer_spread

        response["spread"] = layer_spread.verify(
            inputs[prefix + "layers"],
            inputs[prefix + "documents"],
            response["documents"],
        )
    return response


def repeat_qa(left, right, modes):
    """Re-run variability with identical prompts. No assumption of independent questions across launches."""
    assert left["retrieval_completed"] and right["retrieval_completed"]
    assert left["config"] == right["config"]
    for key in (
        "physical_devices",
        "physical_board",
        "host_modes",
        "prefill_swiglu_arms",
        "attention_binaries",
        "physical_attention_sha256",
        "qkv_binary_sha256",
        "prefill_down_binary",
        "page_size",
        "decode_graph_for_both_arms",
    ):
        assert left[key] == right[key]
    a, b = [sorted(x["retrieval"], key=lambda p: p["case"]) for x in (left, right)]
    assert len(a) == len(b) == 387
    for i, (x, y) in enumerate(zip(a, b)):
        assert x["case"] == y["case"] == i
        assert x["input_token_sha256"] == y["input_token_sha256"]
    out = {}
    for mode in modes:
        out[mode] = audit.qa_comparison([p[mode] for p in a], [p[mode] for p in b])
    return out


def isolated_vector_trial(record, verified):
    """Do not pool screening timings with the independently frozen numbers."""
    cfg = record["config"]
    assert record["completed"] and cfg["standalone_context"] == 32768
    assert cfg["board"] == verified["config"]["board"] and cfg["guard_test"]
    assert cfg["center_sha256"] == verified["config"]["center_sha256"]
    assert cfg["names"] == ["pv8"] + ["alt" + name for name in cfg["tune"][1:]]
    for name in ("s8", "pv8"):
        assert record["sha256"][name] == verified["sha256"][name]
    assert set(record["ranks"]) == {"0", "1"}
    result = {"binary": record["sha256"], "experiments": cfg["tune"]}
    for rank, run in record["ranks"].items():
        assert run["sha256"] == verified["ranks"][rank]["sha256"]
        result[rank] = {}
        for which in cfg["names"][1:]:
            row = run["stats"][which]
            assert row["same_v3"] and row["repeat"] and run["stats"]["pv8"]["repeat"]
            assert row["l2"] < 0.01
            for case in ("normal", "boundary", "stress"):
                info = run[case][which]
                assert info["rejection_exact"] and not info["flag_diff"]
                assert info["error"]["l2"] < 0.01
                assert info["rejects"] == run[case]["pv8"]["rejects"]
            result[rank][which] = {}
            for boundary in ("ready", "times"):
                base = run[boundary]["pv8"]
                assert len(base) == cfg["rounds"]
                result[rank][which][boundary] = audit.latency(
                    base, run[boundary][which]
                )
    return result


def gate_abort(raw):
    """Keep failed preflight observations separate from all usable timings."""
    import math
    import re

    requests = re.findall(
        rb"^FLAGOS_E2E_REQUEST c8_combined ([^\s]+)", raw, re.MULTILINE
    )
    last = requests[-1].decode("ascii")
    assert last in (
        "pv-frozen-audit",
        "pv-inner16-audit",
        "pv-int8-audit",
        "pv-trial-audit",
        "pv-guard-audit",
    )
    section = raw.rsplit(b"FLAGOS_E2E_REQUEST c8_combined " + requests[-1], 1)[-1]
    assert b"FLAGOS_E2E_REQUEST" not in section
    failing = []
    observed = []
    for match in re.finditer(
        rb"PV_GATE_CHECK ([01]) (\d+) ((?:[0-9eE.+-]+ ){4}[0-9eE.+-]+)", section
    ):
        rank, layer = map(int, match.groups()[:2])
        old, half, actual, scales, projection = map(float, match.group(3).split())
        assert all(
            math.isfinite(x) and x >= 0 for x in (old, half, actual, scales, projection)
        )
        observed.append(match.group(0))
        if max(old, actual) >= 0.01:
            reason = (rank, layer, actual) if actual >= 0.01 else (layer, old, half)
            marker = ("AssertionError: " + str(reason)).encode("ascii")
            assert marker in section
            observed.append(marker)
            failing.append(
                {
                    "rank": rank,
                    "layer": layer,
                    "old_pct": 100 * old,
                    "fixpipe_pct": 100 * actual,
                    "scale_delta": scales,
                    "projection_pct": 100 * projection,
                }
            )
    assert failing
    return {"last_request": last, "violations": failing}, b"\n".join(
        requests + observed
    )


def matched_phases(inputs, name, tag):
    """Same call, same inputs and base reference, three threshold policies."""
    import document_proof
    import guard_policy
    import layer_spread
    import phase_pages
    import phase_pair
    import phase_policy

    key = name + "_" + tag
    src = inputs[key + "_documents"]
    pv = src["pv"]
    assert pv["outer_eight"] and not pv.get("candidate_states")
    guard_policy.checked(pv)
    assert pv["thresholds"] == name == "orbit"
    phase_pages.validate(pv)
    spec = pv["paired_phases"]
    assert (
        spec["source"]
        == sha256(
            (Path(__file__).parent / "phase_pair.py")
            .read_bytes()
            .replace(b"\r\n", b"\n")
        ).hexdigest()
    )
    assert spec["tables"] == {k: phase_policy.fingerprint(k) for k in phase_pair.LABELS}
    mid, tail = [inputs[f"{name}_{ctx}"] for ctx in (16384, 32768)]
    cross_check_model(src, mid, tail)
    for path, label in ((mid, "phase16"), (tail, "phase")):
        assert spec[label] == path["sha256"]["legacy"] == path["sha256"]["rotate"]
        for flag in ("threshold_sha256", "threshold_source", "page_source"):
            assert pv[flag] == path["config"][flag]
        assert (
            path["sha256"]["inner16"]
            == pv["inner_mid_sha" if label == "phase16" else "inner_sha"]
        )
    width = tag == "paired_width"
    assert pv["audit_set"] == ("format" if width else "retrieval")
    truth = document_proof.summary(
        src, inputs["phase_manifest" if width else "recall_bf"]
    )
    if key + "_layers" in inputs:
        layer_spread.verify(inputs[key + "_layers"], src, truth)
    rows = src["document_checks"]
    if width:
        import format_stress

        keys = tuple(map(str, format_stress.WIDTHS))
    else:
        keys = ("en16", "zh16", "xml18")
    all_results = phase_pair.combine(rows)
    assert all_results["orbit"]["n"] == len(rows) * 240
    return {
        "overall": all_results,
        "groups": {
            k: phase_pair.combine(rows[i :: len(keys)]) for i, k in enumerate(keys)
        },
        "actual": truth,
    }


def collect(inputs, complete):
    mid, tail = inputs["mid"], inputs["tail"]
    check_arms(mid, mid)
    check_arms(tail, tail)
    assert mid["config"]["board"] == tail["config"]["board"]
    assert mid["config"]["center_sha256"] == tail["config"]["center_sha256"]
    result = {
        "board": tail["config"]["board"],
        "binary": {},
        "archived_fixed_gain": archived_deep_control(tail),
        "logical_normal_path_per_head": logical_coverage(),
        "full_and_ready_ms": {},
        "profiles": {},
    }
    for typ, d in zip(["mid", "tail"], (mid, tail)):
        result["binary"][typ] = d["sha256"]
        result["full_and_ready_ms"][typ] = audit.op(d)
        result["profiles"][typ] = counters(d)
        if complete or (typ + "_matched" in inputs and typ + "_checks" in inputs):
            result[typ + "_matched"] = control(
                inputs[typ + "_matched"], d, inputs[typ + "_checks"]
            )
        if typ + "_abl_0" in inputs and (complete or typ + "_abl_3" in inputs):
            result[typ + "_ablations"] = ablate(inputs, typ)
    for context in MID + TAIL:
        key = f"segment_{context}"
        if key in inputs:
            ref = inputs["mid_matched" if context in MID else "tail_matched"]
            block = four_arms(inputs[key], ref, context)
            result.setdefault("segments", {})[str(context)] = block
    for k, checks, ctx in (
        ("mid_matched", "mid_checks", 16384),
        ("segment_24576", "segment_24576_checks", 24576),
        ("tail_matched", "tail_checks", 32768),
    ):
        if checks in inputs:
            result.setdefault("standalone_cpu", {})[str(ctx)] = standalone_cpu(
                inputs[k], inputs[checks], ctx
            )
    if all(f"wide_panel_{i}" in inputs for i in range(4)):
        result["wide_panel"] = wide_panel(inputs)
    if "gate_check" in inputs:
        result["gate_check"] = gate_audit(inputs)
    if "score_pair" in inputs:
        result["score_pair"] = score_pair(inputs)
    if "wide" in inputs:
        result["score_format_diagnostic"] = score_format_test(inputs)
    if "factor_range" in inputs:
        import factor_range

        result["factor_range"] = factor_range.verify(
            inputs["factor_range"], inputs["real_capture"]
        )
    if "clock" in inputs:
        diag = inputs["clock"]
        assert diag["completed"] and diag["sha256"]["pv8"] != tail["sha256"]["pv8"]
        assert diag["sha256"]["s8"] == tail["sha256"]["s8"]
        assert diag["config"]["board"] == tail["config"]["board"]
        assert diag["config"]["center_sha256"] == tail["config"]["center_sha256"]
        result["instrumented_vector_ticks"] = audit.clocks(diag)
        for rank, rec in diag["ranks"].items():
            assert rec["stats"]["pv8"]["repeat"]
            assert (
                abs(
                    rec["stats"]["pv8"]["l2"]
                    - tail["ranks"][rank]["stats"]["pv8"]["l2"]
                )
                < 1.0e-6
            )
    result["panels"] = panels(inputs, mid, tail)
    result["reference"] = {
        **reference(inputs["mid_torch"], mid, inputs["mid_panel_0"]),
        **reference(
            inputs["tail_torch"], tail, inputs["tail_panel_0"], inputs.get("identity")
        ),
    }
    if "identity" in inputs:
        result["schedule_identical_tensors"] = len(inputs["identity"]["results"])
    for label, name in [("timing", "engine"), ("replication", "replication")]:
        if label not in inputs and (not complete or label == "replication"):
            continue
        d = inputs[label]
        if label == "replication":
            prev = inputs["timing"]
            assert d["trajectory_sha256"] == prev["trajectory_sha256"]
            assert (
                d["config"]["input_token_sha256"]
                == prev["config"]["input_token_sha256"]
            )
            assert d["physical_devices"] == prev["physical_devices"]
            assert d["config"]["config"] == prev["config"]["config"]
            assert d["samples"] != prev["samples"]
        cross_check_model(d, mid, tail)
        result[name] = audit.model(d, tail, mid)
        result[name]["paired_ms"] = [
            [
                round(x[arm][k] * 1e3, 5)
                for arm in ("frozen", "int8")
                for k in ("prefill_s", "decode_s", "wall_s")
            ]
            for x in d["samples"]
        ]
    if "mid_ablations" in result and "tail_ablations" in result:
        result["layer_guard_offline"] = layer_guard(inputs)
    for typ in ("mid", "tail"):
        if typ + "_guard_torch" in inputs:
            result.setdefault("guard_torch", {}).update(
                guarded_panel(inputs, typ, result["layer_guard_offline"]["layers"])
            )
    for study in ("score_grid", "score_qa", "score_text"):
        if study in inputs:
            result[study] = score_transfer(inputs, study)
    if "diagnostic_qa" in inputs:
        result["diagnostic_qa"] = diagnostic_qa(
            inputs, mid, tail, result["layer_guard_offline"]
        )
    for comparison in ("three_way", "four_way"):
        if comparison not in inputs:
            continue
        d = inputs[comparison]
        if comparison == "four_way":
            assert d["pv"]["float_layers"] == result["layer_guard_offline"]["layers"]
        else:
            assert "float_layers" not in d["pv"]
        assert "inner_sha" in d["pv"]
        cross_check_model(d, mid, tail)
        assert d["physical_devices"] == inputs["timing"]["physical_devices"]
        assert d["trajectory_sha256"] == inputs["timing"]["trajectory_sha256"]
        assert (
            d["config"]["input_token_sha256"]
            == inputs["timing"]["config"]["input_token_sha256"]
        )
        result[comparison] = audit.model(
            d, inputs["tail_matched"], inputs["mid_matched"]
        )
        for attr in ("qkv", "gate_impl_and_candidate"):
            assert result[comparison][attr] == result["engine"][attr]
    if complete or ("timing" in inputs and "bf16_time" in inputs):
        result["vs_bf16"] = bf16_speed(
            inputs["bf16_time"], inputs["timing"], result["engine"]
        )
        if "replication" in result:
            result["replication"]["vs_bf16"] = bf16_speed(
                inputs["bf16_time"], inputs["replication"], result["replication"]
            )
    if complete or "recall" in inputs:
        cross_check_model(inputs["recall"], mid, tail)
        result["retrieval_32k"] = audit.retrieval(
            inputs["recall_bf"], [inputs["recall"]]
        )
    if "guard_recall" in inputs:
        trial = inputs["guard_recall"]
        cross_check_model(trial, mid, tail)
        assert trial["pv"]["float_layers"] == result["layer_guard_offline"]["layers"]
        for tag, which in (("inner_mid_sha", "mid"), ("inner_sha", "tail")):
            assert trial["pv"][tag] == inputs[which + "_matched"]["sha256"]["inner16"]
        result["guard_retrieval"] = audit.retrieval(inputs["recall_bf"], [trial])
    if "documents" in inputs:
        cross_check_model(inputs["documents"], mid, tail)
        result["document_accuracy"] = document_accuracy(
            inputs["documents"], inputs["manifest"]
        )
    if "guard_documents" in inputs:
        trial = inputs["guard_documents"]
        cross_check_model(trial, mid, tail)
        config = trial["pv"]
        assert (
            config["shadow_guard"]
            and config["float_layers"] == result["layer_guard_offline"]["layers"]
        )
        for tag, which in (("inner_mid_sha", "mid"), ("inner_sha", "tail")):
            assert config[tag] == inputs[which + "_matched"]["sha256"]["inner16"]
        result["document_guard"] = document_accuracy(trial, inputs["manifest"])
    if "continuation" in inputs:
        trial = inputs["continuation"]
        cross_check_model(trial, mid, tail)
        assert trial["pv"]["float_layers"] == result["layer_guard_offline"]["layers"]
        for tag, which in (("inner_mid_sha", "mid"), ("inner_sha", "tail")):
            assert trial["pv"][tag] == inputs[which + "_matched"]["sha256"]["inner16"]
        result["continuation"] = audit.text_results(
            inputs["text_bf16"], trial, inputs["text_manifest"]
        )
    if complete or ("qa" in inputs and "qa_bf" in inputs):
        cross_check_model(inputs["qa"], mid, tail)
        result["longbench_v2_32k"] = audit.qa_results(
            inputs["qa_bf"], [inputs["qa"]], inputs["manifest"]
        )
    if any(key.startswith("advance_") for key in inputs):
        result["advance"] = advance_runs(inputs, result)
        for key in ("fixed_timing", "fixed_real"):
            if key in inputs:
                result[key] = fixed_replay(inputs, key)
        if any(k.startswith("outer_") for k in inputs):
            result["outer"] = advance_runs(inputs, result, extended=True)
            if "outer_base" in inputs and "outer_validation" in inputs:
                result["outer"]["vs_bf16"] = repeat_bf16(inputs, result["outer"])
    import phase_audit
    import phase_pages

    if "phase_periods" in inputs:
        result["periodic_stress"] = phase_audit.numerical_stress(inputs)
    for i in range(3):
        if f"phase_grid_{i}" in inputs:
            result.setdefault("phase_grid", {})[str(i)] = phase_audit.grids(inputs, i)
    for name in phase_pages.CHOICES[1:]:
        if not any(k.startswith(name + "_") for k in inputs):
            continue
        summary = result[name] = advance_runs(
            inputs, result, extended=True, variant=name
        )
        for key in ("fixed_timing", "fixed_real"):
            if name + "_" + key in inputs:
                summary[key] = fixed_replay(inputs, key, name)
        for tag in ("paired_width", "paired_recall"):
            if name + "_" + tag + "_documents" in inputs:
                summary[tag] = matched_phases(inputs, name, tag)
        joint = phase_audit.jointly_verified(inputs, name)
        if joint:
            summary["joint_pytorch"] = joint
        comparison = phase_audit.compare_campaigns(inputs, name)
        if comparison:
            summary["campaign"] = comparison
        if name + "_base" in inputs and name + "_validation" in inputs:
            records = {
                **inputs,
                **{
                    "outer_" + key: inputs[name + "_" + key]
                    for key in ("validation", "timing", "base")
                },
            }
            summary["vs_bf16"] = repeat_bf16(records, summary)
    repeats = [
        ("qa", "diagnostic_qa", ("frozen", "int8")),
        ("diagnostic_qa", "score_qa", ("frozen", "int8")),
        ("diagnostic_qa", "advance_qa", ("frozen", "inner16", "int8", "guard")),
        # Only the shared modes. The fourth arm deliberately changes the protected layers.
        ("diagnostic_qa", "outer_qa", ("frozen", "inner16", "int8")),
        ("outer_qa", "outer_layer_qa", ("frozen", "guard")),
        ("orbit_qa", "trial_best_qa", ("frozen", "inner16", "guard")),
        ("trial_best_qa", "confirm_qa", ("frozen",)),
        ("trial_best_qa", "actual_qa", ("frozen",)),
    ]
    for name in phase_pages.CHOICES[1:]:
        repeats.append(("outer_qa", name + "_qa", ("frozen", "inner16", "guard")))
        repeats.append((name + "_qa", name + "_layer_qa", ("frozen", "guard")))
    for source, target, arms in repeats:
        if source in inputs and target in inputs:
            result.setdefault("repeat_qa", {})[source + "_to_" + target] = repeat_qa(
                inputs[source], inputs[target], arms
            )
    for test in ("layout_lab", "vector_lab"):
        if test in inputs:
            result[test] = isolated_vector_trial(inputs[test], inputs["advance_32768"])
    for key in inputs:
        if key.startswith("vector_study_"):
            import schedule_evidence
            import vector_study
            import wave_study

            wave_study.verify(inputs[key]["config"])
            ctx = int(key.split("_")[2])
            assert ctx in (16384, 24576, 32768)
            result[key] = vector_study.proof(inputs, key, ctx)
            cfg = inputs[key]["config"]
            for experiment in (
                "lane_sweep",
                "tile_order",
                "interactions",
                "vector_issue",
                "page_pipeline",
                "schedule_mix",
                "affine_issue",
                "affine_stride",
                "mass_strategy",
                "carry_tasks",
                "edge_dma",
                "waves",
            ):
                if cfg.get(experiment):
                    result[key][experiment] = cfg[experiment]
            if cfg["profile"]:
                prof = counters(inputs[key])
                assert set(prof) == set(cfg["profile"])
                assert set(cfg["vector_study"]) <= prof.keys()
                result[key]["profiles"] = prof
            if paired := schedule_evidence.task_boundaries(inputs[key]):
                result[key]["vs_parent"] = paired
            if paired := schedule_evidence.screen(inputs[key]):
                result[key]["vs_fast3"] = paired
        if key.startswith("layer_order_") or (
            key.startswith("vector_study_") and inputs[key]["config"].get("layer_order")
        ):
            import layer_order

            ctx = int(key.split("_")[2])
            assert ctx in (16384, 24576, 32768)
            result.setdefault("layer_order", {})[key] = layer_order.validate(
                inputs, key, ctx
            )
            if key.startswith("vector_study_"):
                result[key]["ordered"] = schedule_evidence.complete(inputs[key])
    for key in inputs:
        if key.startswith("trial_") and not key.endswith(("_layers", "_events")):
            result.setdefault("scheduling", {})[key] = trial_evidence(
                inputs, result, key
            )
    if any(k.startswith("peer_") for k in inputs):
        import schedule_peer

        result["matched_schedule"] = schedule_peer.collect(
            inputs, result, counters, cross_check_model
        )
    for name in ("fixed_timing", "fixed_real"):
        if "scheduled_" + name in inputs:
            assert "peer_32768" in result["matched_schedule"]
            result["scheduled_" + name] = fixed_replay(
                inputs, name, "orbit", schedule="peer"
            )
    if any(k.startswith("confirm_") for k in inputs):
        import confirm_quality

        assert "peer_model_repeat" in result["matched_schedule"]
        result["confirm_quality"] = confirm_quality.collect(inputs, cross_check_model)
    if any(k.startswith("boost_") for k in inputs):
        import schedule_peer

        result["edge_schedule"] = schedule_peer.collect(
            inputs, result, counters, cross_check_model, group="boost"
        )
    for name in ("fixed_timing", "fixed_real"):
        if "edge_" + name in inputs:
            assert "boost_32768" in result["edge_schedule"]
            result["edge_" + name] = fixed_replay(
                inputs, name, "orbit", schedule="boost"
            )
    if any(k.startswith("actual_") for k in inputs):
        import confirm_quality

        assert "boost_model_repeat" in result["edge_schedule"]
        result["actual_quality"] = confirm_quality.collect(
            inputs, cross_check_model, group="boost", prefix="actual"
        )
    if any(k.startswith("recheck") for k in inputs):
        import confirm_quality

        assert "actual_quality" in result
        assert all(
            k.startswith(("recheck2_", "recheck3_"))
            for k in inputs
            if k.startswith("recheck")
        )
        result["repeat_quality"] = confirm_quality.repeat_retrieval(
            inputs, cross_check_model
        )
        if complete:
            assert "combined" in result["repeat_quality"]
    if any(k.startswith("edge_panel_") for k in inputs):
        import schedule_panel

        result["edge_reference"] = schedule_panel.exact_pair(inputs, result)
    if any(k.startswith("scheduled_panel_") for k in inputs):
        import schedule_panel

        result["schedule_reference"] = schedule_panel.collect(inputs, result)
    if "orbit_recall" in inputs:
        import recall_audit

        result["orbit"]["parse_counts"] = recall_audit.breakdown(
            inputs["orbit_recall"], "guard", "frozen"
        )
        runs = sorted(
            k for k in inputs if k.startswith("trial_best_") and k.endswith("_recall")
        )
        if runs:
            result["repeat_recall"] = recall_audit.repeats(inputs, result, runs)
            primary = runs + [k for k in ("actual_recall",) if k in inputs]
            result["primary_drift"] = recall_audit.changes(inputs, primary)
    if "reserve_bf" in inputs:
        import recall_audit

        result["reserve_check"] = recall_audit.reserve(inputs, result)
        if "trial_reserve_recall" in inputs and "actual_reserve_recall" in inputs:
            result["reserve_drift"] = recall_audit.changes(
                inputs, ["trial_reserve_recall", "actual_reserve_recall"]
            )
    if "trial_best_repeat" in inputs:
        import schedule_evidence

        covered = schedule_evidence.coverage(inputs, result)
        if covered:
            result["schedule_coverage"] = covered
    if "scheduled_bf16" in inputs:
        import schedule_evidence

        result["scheduled_validation"] = schedule_evidence.repeat(
            inputs, result, bf16_speed
        )
        if {"peer_model", "peer_model_repeat"} <= inputs.keys():
            result["scheduled_comparison"] = schedule_evidence.matched(
                inputs, result, bf16_speed
            )
    failures = {k[6:]: v for k, v in inputs.items() if k.startswith("abort_")}
    if failures:
        result["failed_prechecks"] = failures
    if "trial_edges_repeat" in inputs:
        import schedule_evidence

        study = "trial_edges"
        result["edge_validation"] = schedule_evidence.repeat(
            inputs, result, bf16_speed, study=study, suffix="_edge"
        )
        covered = schedule_evidence.coverage(
            inputs,
            result,
            study=study,
            studies={
                task: (study + "_" + task, n)
                for task, (_, n) in schedule_evidence.STUDIES.items()
            },
        )
        if covered:
            result["edge_coverage"] = covered
        if {"boost_model", "boost_model_repeat"} <= inputs.keys():
            result["edge_comparison"] = schedule_evidence.matched(
                inputs,
                result,
                bf16_speed,
                study=study,
                group="boost",
                match="edge_schedule",
                validation="edge_validation",
            )
    if "adjacent_segments" in inputs:
        import confirm_quality

        assert "boost_model_repeat" in result["edge_schedule"]
        result["adjacent_profile"] = confirm_quality.segmented_replay(
            inputs["adjacent_segments"],
            inputs["boost_model_repeat"],
            inputs["boost_16384"],
            inputs["boost_32768"],
            cross_check_model,
        )
    if "adjacent_base" in inputs:
        import schedule_evidence

        result["adjacent_baseline"] = schedule_evidence.adjacent_bf16(
            inputs, result, bf16_speed
        )
    if any(k.endswith("_events") for k in inputs):
        import prompt_latency

        result["natural_prompt_latency"] = prompt_latency.collect(inputs)
    return result


def trial_evidence(inputs, result, key):
    """Check both candidate objects against device tests, then verify the model."""
    import phase_pages
    import vector_pair

    d = inputs[key]
    cfg = d["pv"]
    mid, tail = (inputs[f"orbit_{c}"] for c in (16384, 32768))
    cross_check_model(d, mid, tail)
    phase_pages.validate(cfg)
    assert cfg["outer_eight"] and not cfg.get("guard_grid")
    assert cfg["thresholds"] == "orbit" and cfg["no_expand"]
    assert vector_pair.check_pair(cfg, d["pv_shadow"]) == 240
    assert bool(cfg.get("reserve_table")) == key.startswith(
        ("trial_reserve_", "trial_edges_reserve_")
    )
    if cfg.get("peer_control"):
        assert key.endswith("_documents") and cfg["all_documents"]
        assert set(cfg["peer_control"]) == {"peer", "peer16"}
        group = "boost" if key.startswith("trial_edges_") else "peer"
        for ctx in (16384, 24576, 32768):
            tag = "peer16" if ctx == 16384 else "peer"
            assert cfg["peer_control"][tag] == vector_pair.control_source(
                cfg, inputs[f"{group}_{ctx}"], ctx
            )
    spec = cfg["vector_trial"]
    assert set(spec) == {"phase", "phase16"}
    evidence = {"schedule": spec, "sources": {}}
    for tag, ctx in vector_pair.CASES:
        op = inputs[f"orbit_{ctx}"]
        for field in ("threshold_sha256", "threshold_source", "page_source"):
            assert cfg[field] == op["config"][field]
        assert (
            cfg["inner_mid_sha" if ctx == 16384 else "inner_sha"]
            == op["sha256"]["inner16"]
        )
        item = spec[tag]
        assert item["sha"] not in op["sha256"].values()
        # Every study included below has passed vector_study.proof. The
        # shared 24K/32K executable must match both measurements.
        for length in [16384] if ctx == 16384 else [24576, 32768]:
            valid = [
                k
                for k in result
                if k.startswith(f"vector_study_{length}")
                and item["name"] in result[k]["variants"]
                and item["sha"] == result[k]["binaries"][item["name"]]
            ]
            assert valid
            evidence["sources"][str(length)] = sorted(valid)
    if key.endswith("_documents"):
        import document_proof
        import layer_spread

        assert cfg["shadow_guard"] and cfg["route_audit"]
        dataset = cfg.get("audit_set", "qa")
        source = {
            "format": "phase_manifest",
            "retrieval": "recall_bf",
            "source": "text_manifest",
            "qa": "manifest",
        }[dataset]
        if cfg.get("reserve_table"):
            assert dataset == "retrieval"
            source = "reserve_bf"
        evidence["dataset"] = dataset
        evidence["accuracy"] = document_proof.summary(d, inputs[source])
        n = evidence["accuracy"]["prompts"]
        assert all(x["bit_exact_vector_calls"] == 240 for x in d["document_checks"])
        evidence["bit_exact_vector_calls"] = n * 240
        if cfg.get("peer_control"):
            assert all(
                x["bit_exact_protected_calls"] == 48 for x in d["document_checks"]
            )
            evidence["bit_exact_protected_calls"] = n * 48
            evidence["peer_control"] = cfg["peer_control"]
        spread = key.removesuffix("_documents") + "_layers"
        if spread in inputs:
            evidence["spread"] = layer_spread.verify(
                inputs[spread], d, evidence["accuracy"]
            )
    elif key.endswith(("_qa", "_text", "_recall")):
        assert not cfg.get("choice_probe") and not cfg.get("observe_segments")
        assert audit.trial_arms([d]) == list(vector_pair.ARMS)
        assert d["retrieval_completed"]
        if key.endswith("_qa"):
            scores = audit.qa_results(inputs["qa_bf"], [d], inputs["manifest"])
        elif key.endswith("_recall"):
            control = "reserve_bf" if cfg.get("reserve_table") else "recall_bf"
            scores = audit.retrieval(inputs[control], [d])
        else:
            scores = audit.text_results(inputs["text_bf16"], d, inputs["text_manifest"])
        evidence["scores"] = scores
    else:
        assert not cfg.get("all_documents") and not cfg.get("observe_decode")
        assert bool(cfg.get("observe_segments")) == key.endswith("_segments")
        ref = inputs["orbit_timing"]
        assert d["physical_devices"] == ref["physical_devices"]
        assert d["trajectory_sha256"] == ref["trajectory_sha256"]
        assert d["config"]["input_token_sha256"] == ref["config"]["input_token_sha256"]
        report = audit.model(d, tail, mid)
        assert report["arms"] == list(vector_pair.ARMS)
        for attr in ("qkv", "gate_impl_and_candidate"):
            assert report[attr] == result["engine"][attr]
        if cfg.get("observe_segments"):
            import segment_probe

            evidence["segment_diagnostic"] = report
            evidence["segments"] = segment_probe.report(d)
        else:
            evidence["model"] = report
    return evidence


def read(root, files):
    import prompt_latency

    records = {}
    hashes = {}
    retrieval_runs = [
        k for k in files if k.startswith("trial_best_") and k.endswith("_recall")
    ]
    assert len({(root / files[k]).resolve(strict=True) for k in retrieval_runs}) == len(
        retrieval_runs
    )
    for k, v in files.items():
        file = (root / v).resolve(strict=True)
        is_log = k.endswith("_events")
        aborted = k.startswith("abort_")
        suffix = ".log" if is_log or aborted else ".json"
        if root not in file.parents or file.suffix != suffix:
            raise ValueError(v)
        if aborted:
            if file.parent == root:
                assert file.name == k + ".log"
            else:
                assert (
                    file.name == "worker.log"
                    and "quant-attention-resume-attn-" + k[6:] in file.parts
                )
            records[k], raw = gate_abort(file.read_bytes())
        elif is_log:
            owner = k[: -len("_events")]
            main_result = (root / files[owner]).resolve(strict=True)
            assert main_result.parent == file.parent
            if file.parent == root:
                assert file.name == k + ".log"
            else:
                assert file.name == "worker.log"
            records[k], raw = prompt_latency.parse(file.read_bytes())
        else:
            raw = file.read_bytes()
            records[k] = json.loads(raw)
        hashes[k] = sha256(raw).hexdigest()
    for kind in (
        "advance_",
        "outer_",
        "outer_retrieval_",
        "outer_source_",
        "outer_format_",
        "outer_paired_",
        "outer_candidate_",
        *(
            name + "_" + suffix
            for name in ("rotate", "mirror", "xor", "orbit", "roll")
            for suffix in (
                "",
                "retrieval_",
                "source_",
                "paired_",
                "candidate_",
                "format_",
                "paired_width_",
                "paired_recall_",
            )
        ),
    ):
        if kind + "layers" in records:
            assert (
                records[kind + "layers"]["report_sha256"] == hashes[kind + "documents"]
            )
    for name in records:
        if name.startswith("trial_") and name.endswith("_layers"):
            assert (
                records[name]["report_sha256"]
                == hashes[name.removesuffix("_layers") + "_documents"]
            )
    new_trials = [
        hashes[k]
        for k in records
        if k.startswith(("actual_", "recheck")) and k.endswith("_recall")
    ]
    assert len(set(new_trials)) == len(new_trials)
    return records, hashes


def short(data):
    if isinstance(data, dict):
        return {str(k): short(v) for k, v in data.items()}
    if isinstance(data, list):
        return [short(v) for v in data]
    if isinstance(data, float):
        return round(data, 7)
    return data


def main():
    if not __debug__:
        raise SystemExit("Checks require Python assertions. Remove -O.")
    p = argparse.ArgumentParser()
    p.add_argument("filemap", type=Path)
    p.add_argument(
        "--root", type=Path, default=Path("/data/flagos-qwen3-int8-2507/reports")
    )
    p.add_argument(
        "--partial",
        action="store_true",
        help="Inspect completed components during collection",
    )
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    inputs, hashes = read(a.root.resolve(strict=True), audit.load(a.filemap))
    data = collect(inputs, not a.partial)
    data.update(partial=a.partial, sha256=hashes)
    output = (
        json.dumps(
            short(data), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
        )
        + "\n"
    )
    if a.out:
        a.out.write_bytes(output.encode("utf8"))
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
