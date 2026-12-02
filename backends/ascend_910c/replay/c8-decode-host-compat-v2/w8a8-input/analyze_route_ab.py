"""Attribute the matched CANN task traces without double-counting HCCL envelopes."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
from statistics import mean, median, quantiles
import subprocess


STEPS = (9, 57, 105)
N_DECODE = 127
ARMS = ("control", "optimized")
PHASES = ("attention", "moe", "tp_communication", "other", "overlap", "device_gap")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def normalized(value):
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def dimensions(text):
    return [int(x) for x in re.findall(r"\d+", text.split(";", 1)[0])]


def projection_output(row):
    shape = dimensions(row["Output Shapes"])
    return shape[-1] if shape else 0


def projection(row):
    return any(key in normalized(row["OP Type"]) for key in ("matmul", "gemm"))


def classify(row, following):
    op = normalized(row["OP Type"])
    name = row["Op Name"].lower()
    if any(token in op for token in ("allreduceaicpu", "allgatheraicpu", "reducescatteraicpu",
                                     "broadcastaicpu", "alltoallaicpu")):
        return "hccl_envelope", row["OP Type"]
    if name.startswith("hcom_") or op.startswith(("hcom", "hccl")):
        return "tp_communication", row["OP Type"]
    if "routeparallel" in op or "_route_parallel" in name:
        return "moe", "single_token_dispatch_tle"
    if op == "moeinitroutingcustom":
        return "moe", "single_token_dispatch_cann"
    if "decodeaddnormquant" in op or "_decode_add_norm_quant" in name:
        return "attention", "qkv_fused_input"
    if op in ("addrmsnormbias", "rmsnorm"):
        nearby = following[:4]
        next_projection = next((item for item in nearby if projection(item)), None)
        if (next_projection is not None and projection_output(next_projection) == 2560
                and any(normalized(item["OP Type"]) == "dynamicquant" for item in nearby)):
            return "attention", "qkv_input_rms"
    if any(token in op for token in ("fusedinferattention", "pagedattention", "flashattention")):
        return "attention", "paged_attention"
    if "gateupepilogue" in op or "gate_up_epilogue" in name:
        return "moe", "gate_up_triton_epilogue"
    if "downtail" in op or "_down_tail" in name:
        return "moe", "down_triton_tail"
    if "rope" in op or "rotary" in op:
        return "attention", "qk_norm_and_rope"
    if any(token in op for token in ("reshapeandcache", "slotmapping", "cachewrite", "concatandcache")):
        return "attention", "kv_cache"
    if any(token in op for token in ("groupedmatmul", "groupmatmul", "groupedgemm")):
        if "swiglu" in op or projection_output(row) in (768, 384):
            return "moe", "gate_up_and_swiglu_quant"
        if projection_output(row) == 2048:
            return "moe", "down_projection"
        return "moe", "other_grouped_gemm"
    if "swiglu" in op or "siluandmul" in op:
        return "moe", "swiglu"
    if op == "cumsum":
        return "moe", "group_prefix"
    if "moe" in op or "tokenunpermute" in op or "tokenpermute" in op:
        lane = "combine" if "unpermute" in op else "routing_and_dispatch"
        return "moe", lane
    if projection(row):
        n = projection_output(row)
        if n in (2560, 2048):
            return "attention", "qkv_projection" if n == 2560 else "output_projection"
        if n == 128:
            return "moe", "routing_and_dispatch"
        if n >= 75000:
            return "other", "lm_head_and_sampling"
    if "dynamicquant" in op:
        next_projection = next((item for item in following[:4] if projection(item)), None)
        if next_projection is not None and projection_output(next_projection) in (2560, 2048):
            dst = "qkv" if projection_output(next_projection) == 2560 else "o"
            return "attention", dst + "_dynamic_quant"
        return "other", "explicit_quantization"
    if "rmsnorm" in op or "layernorm" in op:
        return "other", "residual_and_norm"
    if any(x in op for x in ("embedding", "argmax", "sampl")):
        return "other", "lm_head_and_sampling"
    if "gather" in op and any(dim in row["Input Shapes"] for dim in ("75968", "151936")):
        return "other", "lm_head_and_sampling"
    return "other", "unassigned_device_work"


def partition(intervals):
    edges = defaultdict(Counter)
    for start, end, section in intervals:
        edges[start][section] += 1
        edges[end][section] -= 1
    active = Counter()
    previous = min(edges)
    total = Counter()
    overlaps = Counter()
    for t, changes in sorted(edges.items()):
        if not active:
            label = "device_gap"
        elif len(active) == 1:
            label = next(iter(active))
        else:
            label = "overlap"
            overlaps["+".join(sorted(active))] += t - previous
        total[label] += t - previous
        for section, change in changes.items():
            active[section] += change
            if active[section] == 0:
                del active[section]
        previous = t
    return total, overlaps


def analyze_csv(path, arm):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda x: Decimal(x["Task Start Time(us)"].strip()))
    assert rows and len({row["Device_id"] for row in rows}) == 1
    counts = Counter(row["OP Type"] for row in rows)
    assert sum(counts[key] for key in counts if "fusedinferattention" in normalized(key)) == 48, counts
    assert sum(counts[key] for key in counts if "groupedmatmul" in normalized(key)) == 96, counts
    assert counts["Cumsum"] == 0, (arm, counts)
    fused = sum(count for key, count in counts.items() if "groupedmatmulswigluquant" in normalized(key))
    tails = sum("gateupepilogue" in normalized(row["OP Type"]) or "gate_up_epilogue" in row["Op Name"].lower()
                for row in rows)
    assert (fused, tails) == (0, 48), (arm, fused, tails)
    down_tails = sum("downtail" in normalized(row["OP Type"]) or "_down_tail" in row["Op Name"].lower()
                     for row in rows)
    unpermutes = sum("moetokenunpermute" in normalized(row["OP Type"]) for row in rows)
    assert (down_tails, unpermutes) == (48, 0), (arm, down_tails, unpermutes, counts)
    fused_qkv = sum("decodeaddnormquant" in normalized(row["OP Type"])
                    or "_decode_add_norm_quant" in row["Op Name"].lower() for row in rows)
    assert fused_qkv == 0, (arm, fused_qkv, counts)
    fast_route = sum("routeparallel" in normalized(row["OP Type"])
                     or "_route_parallel" in row["Op Name"].lower() for row in rows)
    native_route = sum(normalized(row["OP Type"]) == "moeinitroutingcustom" for row in rows)
    assert (fast_route, native_route) == ((48, 0) if arm == "optimized" else (0, 48)), (
        arm, fast_route, native_route, counts
    )
    assert counts["QuantBatchMatmulV3"] == 96, (arm, counts)
    origin = Decimal(rows[0]["Task Start Time(us)"])
    kernels = defaultdict(float)
    intervals, subtask = [], defaultdict(float)
    leaves = defaultdict(float)
    for index, row in enumerate(rows):
        duration = float(row["Task Duration(us)"])
        if duration <= 0:
            continue
        stage, leaf = classify(row, rows[index + 1:index + 5])
        begin = float(Decimal(row["Task Start Time(us)"]) - origin)
        kernels[stage] += duration
        subtask[leaf] += duration
        leaves[(stage, leaf, row["OP Type"], row["Output Shapes"])] += duration
        if stage != "hccl_envelope":
            intervals.append((begin, begin + duration, stage))
    exclusive, interleaved = partition(intervals)
    return {
        "device": rows[0]["Device_id"], "total_tasks": len(rows), "kernel_counts": dict(counts), "route_counts": [fast_route, native_route],
        "trace_ms": sum(exclusive.values()) / 1000,
        "exclusive_ms": {stage: exclusive[stage] / 1000 for stage in PHASES},
        "overlaps_ms": {pair: time / 1000 for pair, time in interleaved.items()},
        "kernel_sum_ms": {stage: time / 1000 for stage, time in kernels.items()},
        "subtask_sum_ms": {leaf: time / 1000 for leaf, time in subtask.items()},
        "task_signatures_ms": [{"stage": key[0], "category": key[1], "type": key[2], "output_shape": key[3],
                                "ms": time / 1000} for key, time in sorted(leaves.items(), key=lambda kv: -kv[1])],
    }


def export(rank_dir, destination):
    original, = rank_dir.glob("*_ascend_pt")
    copied = destination / original.name
    shutil.copytree(original, copied)
    prof, = copied.glob("PROF_*")
    process = subprocess.run(["msprof", "--export=on", f"--output={prof}"], capture_output=True,
                             text=True, check=False)
    (copied / "msprof-export.log").write_text(process.stdout + process.stderr)
    assert process.returncode == 0, (rank_dir, process.stderr[-2800:])
    csv_file, = prof.rglob("op_summary*.csv")
    return csv_file


def averaged(items, key):
    names = set().union(*(item[key] for item in items))
    return {name: mean(item[key].get(name, 0) for item in items) for name in sorted(names)}


def main():
    output = Path("/result")
    runs, raw = {}, {}
    report = {"arms": runs, "steps": STEPS, "completed": False}
    for arm in ARMS:
        source = Path(f"/trace-{arm}")
        path = source / f"{arm}.json"
        host = json.loads(path.read_bytes())
        assert host["completed"] and host["setup"]["graph"] == "FULL_DECODE_ONLY"
        assert host["setup"]["decode_prefix"] and host["physical_devices"] == [2, 3]
        assert len(host["samples"]) == host["rounds"] == 8
        raw[arm] = host
        workers = host["stream_events"]["workers"]
        stages = []
        for worker in workers:
            steps = worker["steps"]
            assert len(steps) == N_DECODE
            stages.append({
                "rank": worker["rank"], "step_avg_ms": mean(step["device_step_ms"] for step in steps),
                "inter_step_avg_ms": mean(step["device_inter_step_ms"] for step in steps[1:]),
                "worker_execute_median_us": median(step["worker_execute_us"] for step in steps),
                "worker_sample_median_us": median(step["worker_sample_us"] for step in steps),
            })
        traces = []
        for rank in (0, 1):
            for step in STEPS:
                relative = Path(arm) / f"rank{rank}" / f"step{step}"
                csv_file = export(source / "traces" / relative, output / relative)
                record = analyze_csv(csv_file, arm)
                record.update(rank=rank, step=step, path=str(csv_file.relative_to(output)), sha256=digest(csv_file))
                traces.append(record)
                print("FLAGOS_DECODE_ATTRIBUTION", arm, rank, step, record["exclusive_ms"], flush=True)
        decode_sample_ms = [x["decode_s"] * 1000 for x in host["samples"]]
        runs[arm] = {
            "host_report_sha256": digest(path), "setup": host["setup"], "hot_medians": host["medians"],
            "hot_sample_decode_ms": decode_sample_ms,
            "hot_decode_iqr_ms": quantiles(decode_sample_ms, method="inclusive")[::2],
            "routing_build": host["routing_build"],
            "hot_decode_ms_per_token": host["medians"]["decode_s"] * 1000 / N_DECODE,
            "event_request": host["stream_events"]["request"], "events_by_rank": stages,
            "trace_request": host["device_trace"]["request"], "schedule": host["scheduler"], "traces": traces,
            "avg_trace_ms": mean(row["trace_ms"] for row in traces),
            "avg_exclusive_ms": averaged(traces, "exclusive_ms"),
            "avg_kernel_sum_ms": averaged(traces, "kernel_sum_ms"),
            "avg_subtask_sum_ms": averaged(traces, "subtask_sum_ms"),
        }
        (output / "report.partial.json").write_text(json.dumps(report, indent=2) + "\n")
    b, w = [runs[key] for key in ARMS]
    for key in ("input_tokens", "output_tokens", "input_token_sha256", "prefill_chunk", "graph"):
        assert b["setup"][key] == w["setup"][key], key
    assert b["setup"] == w["setup"]
    report["worker_receipts"] = {arm: raw[arm]["operator_build"] for arm in ARMS}
    report["physical_devices"] = raw["control"]["physical_devices"]
    report["output_token_hashes"] = {
        arm: [row["output_token_sha256"] for row in raw[arm]["samples"]] for arm in ARMS
    }
    report["same_generated_ids_by_round"] = [
        stock == candidate for stock, candidate in zip(*(report["output_token_hashes"][key] for key in ARMS))
    ]
    report["request_speedups"] = {key: b["hot_medians"][key] / w["hot_medians"][key]
                                  for key in ("prefill_s", "decode_s", "wall_s")}
    report["saved_decode_ms"] = (b["hot_medians"]["decode_s"] - w["hot_medians"]["decode_s"]) * 1000
    report["saved_wall_ms"] = (b["hot_medians"]["wall_s"] - w["hot_medians"]["wall_s"]) * 1000
    report["extra_hot_decode_ms_per_token"] = w["hot_decode_ms_per_token"] - b["hot_decode_ms_per_token"]
    gate_parts = ("gate_up_and_swiglu_quant", "gate_up_triton_epilogue", "swiglu")
    report["gate_up_trace_us_per_layer"] = {
        arm: sum(runs[arm]["avg_subtask_sum_ms"].get(part, 0) for part in gate_parts) * 1000 / 48
        for arm in ARMS
    }
    down_parts = ("down_projection", "down_triton_tail", "combine")
    report["down_projection_and_combine_us_per_layer"] = {
        arm: sum(runs[arm]["avg_subtask_sum_ms"].get(part, 0) for part in down_parts) * 1000 / 48
        for arm in ARMS
    }
    dispatch_parts = ("single_token_dispatch_tle", "single_token_dispatch_cann")
    report["dispatch_us_per_layer"] = {
        arm: sum(runs[arm]["avg_subtask_sum_ms"].get(part, 0) for part in dispatch_parts) * 1000 / 48
        for arm in ARMS
    }
    for key in ("avg_exclusive_ms", "avg_kernel_sum_ms", "avg_subtask_sum_ms"):
        report[key + "_delta"] = {name: w[key].get(name, 0) - b[key].get(name, 0)
                                    for name in sorted(set(b[key]) | set(w[key]))}
    report["completed"] = True
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("FLAGOS_ROUTE_E2E_RESULT", report["saved_decode_ms"], report["saved_wall_ms"],
          report["request_speedups"], report["gate_up_trace_us_per_layer"],
          report["dispatch_us_per_layer"], report["same_generated_ids_by_round"], flush=True)


if __name__ == "__main__":
    main()
