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


def check_arms(op, candidate):
    assert op["completed"] and not op["config"].get("diagnose")
    assert op["config"]["board"] == candidate["config"]["board"]
    assert op["config"]["center_sha256"] == candidate["config"]["center_sha256"]
    assert op["config"]["wide"] == op["config"]["mid"] == candidate["config"]["mid"]
    assert op["config"]["contexts"] == list(MID if candidate["config"]["mid"] else TAIL)
    for n in ("pv8", "f16" if op["config"]["mid"] else "s8"):
        assert op["sha256"][n] == candidate["sha256"][n]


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
    for item in detail.values():
        del item["matched_fixed"]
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
        (check,) = [row for row in checks if row["rank"] == int(rank)]
        assert check["rows"] == 8192 and check["ctx"] == max(v2["config"]["contexts"])
        for k in ("pv8/contract", "inner16/contract"):
            item = check["metrics"][k]
            assert item["count"] == 16 * 8192 and item["l2"] < 0.01
            summary[k + "_pct"] = 100 * item["l2"]
        result[rank] = summary
    return result


def cross_check_model(d, mid, tail):
    assert d["pv"]["sha"] == tail["sha256"]["pv8"]
    assert d["pv"]["mid_sha"] == mid["sha256"]["pv8"]
    assert d["pv"]["center_sha256"] == tail["config"]["center_sha256"]
    assert d["physical_board"] == tail["config"]["board"]
    assert d["pv"]["contexts"] == list(MID + TAIL)
    assert d["pv"]["layers"] == list(range(48))
    assert len(d["pv_shadow"]) == 2
    for worker in d["pv_shadow"]:
        rec = worker["checks"]
        assert len(rec) == len(audit.SITES)
        assert {(x["layer"], x["context"]) for x in rec} == audit.SITES
        assert all(
            x["rejection_exact"] and not x["flag_diff"] and x["l2"] < 0.01 for x in rec
        )


def bf16_speed(bf, pair, engine):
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
        assert max(w["replaced"] for w in workers) == 128
    out = {}
    for k in ("prefill_s", "decode_s", "wall_s"):
        baseline = median(x[k] for x in bf["fixed"])
        assert abs(baseline - bf["fixed_median"][k]) < 1.0e-7
        out[k] = {
            "bf16_ms": 1000 * baseline,
            "frozen_x": 1000 * baseline / engine["timing_ms"][k]["left"],
            "pv8_x": 1000 * baseline / engine["timing_ms"][k]["right"],
        }
    return out


def collect(inputs, complete):
    mid, tail = inputs["mid"], inputs["tail"]
    check_arms(mid, mid)
    check_arms(tail, tail)
    assert mid["config"]["board"] == tail["config"]["board"]
    assert mid["config"]["center_sha256"] == tail["config"]["center_sha256"]
    result = {
        "board": tail["config"]["board"],
        "binary": {},
        "full_and_ready_ms": {},
        "profiles": {},
    }
    for typ, d in zip(["mid", "tail"], (mid, tail)):
        result["binary"][typ] = d["sha256"]
        result["full_and_ready_ms"][typ] = audit.op(d)
        result["profiles"][typ] = counters(d)
        if complete or typ + "_matched" in inputs:
            result[typ + "_matched"] = control(
                inputs[typ + "_matched"], d, inputs[typ + "_checks"]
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
    if complete or "timing" in inputs:
        d = inputs["timing"]
        cross_check_model(d, mid, tail)
        result["engine"] = audit.model(d, tail, mid)
        result["engine"]["paired_ms"] = [
            [
                round(x[arm][k] * 1e3, 5)
                for arm in ("frozen", "int8")
                for k in ("prefill_s", "decode_s", "wall_s")
            ]
            for x in d["samples"]
        ]
    if complete or ("timing" in inputs and "bf16_time" in inputs):
        result["vs_bf16"] = bf16_speed(
            inputs["bf16_time"], inputs["timing"], result["engine"]
        )
    if complete or "recall" in inputs:
        cross_check_model(inputs["recall"], mid, tail)
        result["retrieval_32k"] = audit.retrieval(
            inputs["recall_bf"], [inputs["recall"]]
        )
    if complete or "qa" in inputs:
        cross_check_model(inputs["qa"], mid, tail)
        result["longbench_v2_32k"] = audit.qa_results(
            inputs["qa_bf"], [inputs["qa"]], inputs["manifest"]
        )
    return result


def read(root, files):
    records = {}
    hashes = {}
    for k, v in files.items():
        file = (root / v).resolve(strict=True)
        if root not in file.parents or file.suffix != ".json":
            raise ValueError(v)
        raw = file.read_bytes()
        records[k] = json.loads(raw)
        hashes[k] = sha256(raw).hexdigest()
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
