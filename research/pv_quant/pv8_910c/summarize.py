"""Check the C8 evidence invariants and summarize one host JSON. No device required."""

from __future__ import annotations

import argparse
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import median

F16 = "efb43bf981c9331a3416bc588b3d02e092245e9adf778327cb57303fa87afa51"
S8 = "828a642e8f52487415fe196eacc39ed24cd6bb79b826332adadab46d13f27bef"


def pair(before, after):
    assert len(before) == len(after) > 0
    assert all(isfinite(v) and v > 0 for v in before + after)
    b, a = median(before), median(after)
    diff = [x - y for x, y in zip(before, after)]
    return {
        "baseline_ms": b,
        "candidate_ms": a,
        "speedup": b / a,
        "delta_ms": b - a,
        "paired_median_ms": median(diff),
        "wins": sum(x > 0 for x in diff),
        "rounds": len(diff),
    }


def standalone(doc):
    assert doc["completed"] and sorted(doc["ranks"]) == ["0", "1"]
    result = {}
    for rank, d in doc["ranks"].items():
        assert all(v["repeat"] for v in d["stats"].values())
        for tag in ("normal", "stress", "boundary"):
            sample = d[tag]["pv8"]
            assert sample["rejection_exact"] and sample["flag_diff"] == 0
        rec = {
            "qkv_sha256": d["sha256"],
            "guard_rejections": [
                d[t]["pv8"]["rejects"] for t in ("normal", "stress", "boundary")
            ],
        }
        for b in ("times", "ready"):
            x = d[b]
            assert all(len(v) == doc["config"]["rounds"] for v in x.values())
            rec[b] = {k: pair(x[k], x["pv8"]) for k in x if k != "pv8"}
        if d.get("profiles"):
            perf = {}
            for name, k in d["profiles"].items():
                perf[name] = {}
                for run in ("direct", "graph"):
                    (item,) = k[run]["kernels"].values()
                    keep = {
                        "Duration(us)",
                        "aic_GM_to_L1_datas(KB)",
                        "aic_read_main_memory_datas(KB)",
                        "aic_write_main_memory_datas(KB)",
                        "aic_L0C_to_GM_datas(KB)",
                    }
                    perf[name][run] = {
                        m: v
                        for m, v in item["median_counters"].items()
                        if m in keep or m.endswith("time(us)")
                    }
            rec["profiles"] = perf
        result[rank] = rec
    return {"binaries": doc["sha256"], "config": doc["config"], "ranks": result}


def dispatch_id(pv, layer, context):
    if pv.get("depth_policy") is not None:
        from mixed_depth import expected

        return expected(pv, layer, context)
    return pv["mid_sha"] if context == 16384 else pv["sha"]


def model(doc):
    pv = doc["pv"]
    if pv.get("depth_policy") is not None:
        from mixed_depth import D3_CENTER, D6_CENTER, plan

        policy = plan()
        assert policy == pv["depth_policy"]
        assert pv["three_center"] == D3_CENTER and pv["center_sha256"] == D6_CENTER
        assert policy["digests"] == {
            "mid": pv["mid_sha"],
            "short": pv["three_sha"],
            "long": pv["sha"],
        }
    contexts = set(pv["contexts"])
    control = pv.get("control", "frozen")
    assert control in ("frozen", "matched")
    if control == "matched":
        assert (
            pv["control_sha"] == F16
            and pv["wide"]
            and contexts == {16384, 24576, 32768}
        )
    assert pv["layers"] == list(range(48)) and pv["baseline"] == S8
    assert doc["physical_board"] == pv["board"]
    assert doc["physical_devices"] == [2 * pv["board"], 2 * pv["board"] + 1]
    assert sorted(x["rank"] for x in doc["pv_shadow"]) == [0, 1]
    assert doc["config"]["config"]["tensor_parallel_size"] == 2
    assert (
        doc["config"]["config"]["compilation_config"]["cudagraph_mode"]
        == "FULL_DECODE_ONLY"
    )
    assert (
        doc["config"]["input_tokens"] == 32768 and doc["config"]["output_tokens"] == 128
    )
    result = {
        "control": control,
        "skip_v_expand": bool(pv.get("no_expand")),
        "control_uses_projected_v": bool(pv.get("direct_v")),
        "center_sha256": pv["center_sha256"],
        "prefix_sha256": pv.get("prefix_sha256"),
        "physical_board": pv["board"],
        "physical_devices": doc["physical_devices"],
        "input_sha256": doc["config"]["input_token_sha256"],
        "long_binary": pv["sha"],
        "mid_binary": pv.get("mid_sha"),
        "contexts": sorted(contexts),
        "outer_prefill": doc["config"]["prefill_chunk"],
        "vllm": doc["config"]["versions"]["vllm"],
        "cudagraph_mode": doc["config"]["config"]["compilation_config"][
            "cudagraph_mode"
        ],
        "shadow_flag_changes": sum(
            c["flag_diff"] for w in doc["pv_shadow"] for c in w["checks"]
        ),
    }

    def check_workers(workers, mode):
        assert sorted(w["rank"] for w in workers) == [0, 1]
        want = (
            {(l, c, dispatch_id(pv, l, c)) for l in range(48) for c in contexts}
            if mode != "frozen"
            else set()
        )
        if mode == "matched":
            want = {(l, c, F16) for l in range(48) for c in contexts}
        for w in workers:
            assert w["mode"] == mode
            if pv.get("direct_v"):
                assert control == "matched" and pv["no_expand"]
                assert sorted(w["direct_layers"]) == (
                    pv["layers"] if mode == "matched" else []
                )
            assert len(w["hits"]) == len(want) and set(map(tuple, w["hits"])) == want

    check_workers(doc["pv_shadow"], "shadow")
    if doc.get("shadow_only"):
        if pv.get("transfer"):
            assert doc["calibration_input_sha256"] != result["input_sha256"]
            result["calibration_sha256"] = doc["calibration_input_sha256"]
        if "natural_workers" in doc:
            check_workers(doc["natural_workers"], "int8")
            result["natural_output_sha256"] = [
                doc["natural_frozen_sha"],
                doc["natural_int8_sha"],
            ]
            if "natural_checks" in doc:
                checks = doc["natural_checks"]
                result["natural_checks"] = checks
                if pv.get("compare_natural"):
                    assert pv["control_sha"] == F16
                    check_workers(doc["natural_matched_workers"], "matched")
                    result["natural_matched_sha256"] = doc["natural_matched_sha"]
                for pair_record in checks.values():
                    assert (
                        0
                        <= pair_record["same_prefix"]
                        <= pair_record["same_positions"]
                        <= 128
                    )
        if pv.get("teacher"):
            tv = doc["next_token"]
            assert tv["positions"] == 128 and tv["vocab"] > 100000 and tv["rank"] == 0
            names = (
                ["frozen", "matched", "direct", "int8"]
                if pv["wide"]
                else ["frozen", "int8"]
            )
            if pv.get("prefix_sha256") and not pv.get("paged_v"):
                names.append("cached8")
            repeat_count = max(4, len(names))
            assert tv["modes"] == sorted(names) and tv["rounds"] == repeat_count
            assert tv["orders"] == [
                names[i:] + names[:i]
                for i in [s % len(names) for s in range(repeat_count)]
            ]
            assert len(tv["values"]) == len(names) * (len(names) + 1) // 2
            for key, rec in tv["values"].items():
                a, b = key.split("/")
                assert a in names and b in names and a <= b
                assert rec["pairs"] == (
                    repeat_count * (repeat_count - 1) // 2 if a == b else repeat_count
                )
                assert (
                    len(rec["per_pair_tv"]) == rec["pairs"]
                    and len(rec["per_position_tv"]) == 128
                )
                for col in ("per_pair_tv", "per_position_tv"):
                    assert abs(sum(rec[col]) / len(rec[col]) - rec["tv"]) < 1e-6
                assert 0 <= rec["tv"] <= 1.000001 and 0 <= rec["top1"] <= 1
            result["next_token"] = tv
        return result
    assert doc["completed"] and doc["host_modes"] == ["arg_cache"]
    assert doc["prefill_swiglu_arms"] == ["pipe8"]
    for tag in (control, "int8"):
        gate = doc["full_tail_reference"][tag]
        assert sorted(g["rank"] for g in gate) == [0, 1]
        gate_metrics = {}
        for col, metric in [
            ("checks", "relative_l2"),
            ("checks", "fixpipe_order_l2"),
            ("full_checks", "relative_l2"),
        ]:
            values = [v[metric] for g in gate for v in g[col]]
            assert max(values) < 0.01
            gate_metrics[col + "/" + metric] = max(values)
        result[tag + "_gate_assertions"] = gate_metrics
    for items in (doc["warmups"], doc["samples"]):
        assert all(
            row["order"] == ([control, "int8"] if (i % 2) == 0 else ["int8", control])
            for i, row in enumerate(items)
        )
    for s in doc["warmups"] + doc["samples"]:
        assert sorted(s["order"]) == sorted([control, "int8"])
        for tag in (control, "int8"):
            e = s[tag]
            check_workers(e["pv_workers"], tag)
            assert e["decode_graph_replays"] == 127
            assert e["output_token_sha256"] == doc["trajectory_sha256"]
            assert sorted(p["rank"] for p in e["fixed_decode_workers"]) == [0, 1]
            assert all(p["replaced"] == 128 for p in e["fixed_decode_workers"])
            assert sorted(p["rank"] for p in e["host_workers"]) == [0, 1]
            assert all(
                not p["graph_fallbacks"] and p["verified_layers"] == 127 * 48
                for p in e["host_workers"]
            )
            assert sorted(p["rank"] for p in e["attention_dispatch"]) == [0, 1]
            for state in e["attention_dispatch"]:
                expected = {"16384": F16, "24576": S8, "32768": S8}
                if tag == "matched":
                    expected = dict.fromkeys(expected, F16)
                if tag == "int8":
                    expected.update({str(c): dispatch_id(pv, 47, c) for c in contexts})
                assert state["context_calls"] == {k: 48 for k in expected}
                assert state["last_binaries"] == expected
                if pv.get("no_expand"):
                    assert state["expanded_layers"] == (
                        0 if tag == "int8" or pv.get("direct_v") else 48
                    )
    result.update(
        warmups=len(doc["warmups"]),
        replays_per_rank=127,
        trajectory_sha256=doc["trajectory_sha256"],
    )
    for name in ("prefill_s", "decode_s", "wall_s"):
        result[name[:-2]] = pair(
            *[[s[arm][name] * 1e3 for s in doc["samples"]] for arm in (control, "int8")]
        )
    return result


def accuracy(rows):
    assert all(v["contract"]["l2"] < 0.01 for v in rows)
    out = {}
    for ctx in sorted({a["context"] for a in rows}):
        x = [a for a in rows if a["context"] == ctx]
        assert len(x) == 96 and {(v["rank"], v["layer"]) for v in x} == {
            (r, l) for r in range(2) for l in range(48)
        }
        assert len({v["binary"] for v in x}) == 1 and len({v["rows"] for v in x}) == 1
        rec = {
            "binary": x[0]["binary"],
            "prefix_sha256": x[0].get("prefix_sha256"),
            "layers_per_rank": 48,
            "ranks": 2,
            "queries_per_case": x[0]["rows"],
            "head_rows": sum(v["rows"] * v["heads"] for v in x),
            "fallback_rows": sum(v["fallback_rows"] for v in x),
            "changed_vs_archive": sum(v["route_diff"] for v in x),
        }
        if "floor_contract" in x[0]:
            assert len({v["floor_binary"] for v in x}) == 1
            assert len({v["floor_sha256"] for v in x}) == 1
            assert all(v["floor_contract"]["l2"] < 0.01 for v in x)
            rec["floor_binary"] = x[0]["floor_binary"]
            rec["floor_sha256"] = x[0]["floor_sha256"]
        if "first_mass" in x[0]:
            count = rec["head_rows"] - rec["fallback_rows"]
            assert count > 0
            for key in ("first_mass", "recent_mass"):
                rec[key] = sum(v[key] for v in x) / count
            assert 0 <= rec["first_mass"] + rec["recent_mass"] <= 1.00001
        for m in x[0]:
            if not isinstance(x[0][m], dict) or "l2" not in x[0][m]:
                continue
            peak = max(x, key=lambda v: v[m]["l2"])
            rec[m] = {
                "l2": sqrt(
                    sum(v[m]["sq_error"] for v in x) / sum(v[m]["sq_norm"] for v in x)
                ),
                "worst_l2": peak[m]["l2"],
                "worst_case": [peak["rank"], peak["layer"]],
                "below_1pct": sum(v[m]["l2"] < 0.01 for v in x),
            }
        for newer, older in (
            ("raw", "matched_raw"),
            ("full", "archive_full"),
            ("full", "matched_full"),
            ("raw", "direct_raw"),
            ("full", "direct_full"),
            ("raw", "cached_raw"),
            ("full", "cached_full"),
        ):
            if newer in rec and older in rec:
                rec[newer + "_wins_vs_" + older] = sum(
                    v[newer]["l2"] < v[older]["l2"] for v in x
                )
        out[str(ctx)] = rec
    return out


def panel(doc):
    """Aggregate true model cases. Never sum over lengths with duplicated setup."""
    cfg = doc["config"]
    contexts = cfg["contexts"]
    assert doc["completed"] and set(cfg["ranks"]) == {0, 1}
    assert doc["sha256"]["f16" if cfg["mid"] else "s8"] == (F16 if cfg["mid"] else S8)
    if cfg["wide"]:
        assert doc["sha256"]["f16"] == F16
    if cfg.get("raw_control"):
        assert doc["sha256"]["raw16"] == F16
        if cfg.get("paged_v"):
            assert cfg.get("prefix_sha256") and "cached8" not in doc["sha256"]
        elif cfg.get("prefix_sha256"):
            assert doc["sha256"]["cached8"] == doc["sha256"]["pv8"]
    if "floor8" in doc["sha256"]:
        assert cfg["floor_binary"] == doc["sha256"]["floor8"]
        assert all(
            r["metrics"]["floor8"]["matched_diff"] == 0
            and r["metrics"]["floor8"]["matched_exact"]
            and r["metrics"]["floor8"]["common_fallback_exact"]
            for r in doc["records"]
        )
    cases = doc["records"]
    assert len(cases) == 96 * len(contexts)
    assert all(a["bitwise"] for a in cases)
    out = {
        "binaries": doc["sha256"],
        "full_queries": cfg.get("export_all", False),
        "prefix_sha256": cfg.get("prefix_sha256"),
    }
    if "floor8" in doc["sha256"]:
        out["floor_sha256"] = cfg["floor_sha256"]
    for ctx in contexts:
        a = [t for t in cases if t["context"] == ctx]
        assert {(t["rank"], t["layer"]) for t in a} == {
            (i, l) for i in [0, 1] for l in range(48)
        }
        p = [t["metrics"]["pv8"] for t in a]
        assert all(t["matched_exact"] and t["common_fallback_exact"] for t in p)
        x = {
            k: sum(t[k] for t in p)
            for k in (
                "rejects",
                "frozen_rejects",
                "matched_diff",
                "flag_diff",
                "route_diff",
            )
        }
        x.update(reproduced=len(a), tiles=len(a) * 1024)
        if cfg.get("panel_rounds"):
            rows = [t["panel_ms"] for t in a]
            assert all(
                set(t) == set(doc["sha256"])
                and all(len(v) == cfg["panel_rounds"] for v in t.values())
                for t in rows
            )
            x["rounds_per_layer"] = cfg["panel_rounds"]
            # Per-rank per-layer median, with all 96 instances weighted equally.
            med = {k: [median(t[k]) for t in rows] for k in rows[0]}
            x["case_medians"] = {
                k: pair(u, med["pv8"]) for k, u in med.items() if k != "pv8"
            }
        out[str(ctx)] = x
    return out


def summarize(doc):
    if isinstance(doc, list):
        if "metrics" in doc[0]:
            assert len(doc) == 2 and all(
                r["metrics"]["pv8/contract"]["l2"] < 0.01 for r in doc
            )
            return [{k: v["l2"] for k, v in r["metrics"].items()} for r in doc]
        return accuracy(doc)
    if "pv" in doc:
        return model(doc)
    if "records" in doc:
        return panel(doc)
    return standalone(doc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("json_file", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            summarize(json.loads(args.json_file.read_text(encoding="utf-8"))),
            indent=2,
            allow_nan=False,
        )
    )
