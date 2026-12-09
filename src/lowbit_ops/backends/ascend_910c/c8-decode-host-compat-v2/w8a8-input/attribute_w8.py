"""Attribute actual W8A8 kernels and keep wall/event and raw task measurements distinct."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys


PREFILL = {
    "FusedInferAttentionScore": "attention_main",
    "token_prefill_carried": "attention_main",
    "QuantBatchMatmulV3": "dense_qkv_o",
    "MatMulV2": "router_and_head_matmul",
    "GroupedMatmulSwigluQuant": "moe_gate_up_fused",
    "grouped_live": "moe_down_and_writeback",
    "MoeInitRoutingCustom": "moe_dispatch",
    "MoeGatingTopK": "moe_topk",
    "AddRmsNormBias": "rms_and_residual",
    "RmsNorm": "rms_and_residual",
    "split_qkv_rmsnorm_rope_kernel": "qk_norm_rope",
    "DynamicQuant": "projection_quant",
    "Cumsum": "moe_metadata",
    "prepare_and_clear": "moe_metadata",
    "TensorMove": "layout_copy_cast",
    "Cast": "layout_copy_cast",
    "quantize_nearest_even": "attention_aux",
    "write_split_resident_kv": "attention_aux",
    "pack_physical_value": "attention_aux",
    "ReshapeAndCacheNdKernel": "attention_aux",
    "_compute_slot_mapping_kernel": "attention_aux",
    "prepare_epilogue_fallback_tiles": "attention_aux",
    "pack_and_describe": "attention_aux",
    "token_prefill_grouped_output": "attention_aux",
    "pack_fallback_inputs": "attention_aux",
}
MAJOR_MATMUL = ("dense_qkv_o", "router_and_head_matmul", "moe_gate_up_fused", "moe_down_and_writeback")
ENVELOPES = ("allreduceaicpu", "allgatheraicpu", "alltoallaicpu", "reducescatteraicpu", "broadcastaicpu")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(root, filename):
    return json.loads((root / filename).read_bytes())


def union_length(intervals):
    total = Decimal(0)
    last = None
    for start, end in sorted(intervals):
        if last is None:
            total += end - start
        elif end > last:
            total += end - max(start, last)
        last = end if last is None else max(end, last)
    return float(total) / 1000


def sample_trace(path, expected, prefill, classify):
    assert digest(path) == expected, path
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: Decimal(row["Task Start Time(us)"].strip()))
    totals = defaultdict(float)
    counts = Counter()
    device, comm, all_tasks = [], [], []
    for index, row in enumerate(rows):
        duration = Decimal(row["Task Duration(us)"].strip())
        if duration <= 0:
            continue
        op, name = row["OP Type"], row["Op Name"]
        optype = op.lower()
        counts[op] += 1
        if any(k in optype for k in ENVELOPES):
            totals["hccl_host_envelope"] += float(duration) / 1000
            continue
        start = Decimal(row["Task Start Time(us)"].strip())
        interval = start, start + duration
        if name.lower().startswith("hcom_") or optype.startswith(("hcom", "hccl")):
            category = "communication"
            comm.append(interval)
        else:
            if prefill:
                category = PREFILL.get(op, "other")
            else:
                stage, leaf = classify(row, rows[index + 1:index + 5])
                category = leaf
                if leaf in ("lm_head_and_sampling", "routing_and_dispatch") and "matmul" in optype:
                    category = "lm_head_matmul" if stage == "other" else "router_matmul"
            device.append(interval)
        totals[category] += float(duration) / 1000
        all_tasks.append(interval)
    assert device
    elapsed = dict(totals)
    proof = {"has_no_hccl_envelope_in_device_union": True, "device_union_ms": union_length(device),
             "communication_union_ms": union_length(comm), "all_device_and_communication_union_ms": union_length(all_tasks)}
    return {"kernel_ms": elapsed, "counts": dict(counts), "union": proof,
            "task_sha256": expected}


def average(rows, field):
    keys = set().union(*(row[field] for row in rows))
    return {key: mean(row[field].get(key, 0.0) for row in rows) for key in sorted(keys)}


def main(root, output):
    sys.path.insert(0, str(root / "tle-e2e-decode-route-result-input"))
    from analyze_route_ab import classify

    prefill_export = root / "tle-e2e-w8a8-prefill-export"
    prefill_host_path = root / "tle-e2e-w8a8-prefill-profile/optimized/optimized.json"
    prefill = read(prefill_export, "inventory.json")
    host = json.loads(prefill_host_path.read_bytes())
    decode_root = root / "tle-e2e-decode-route-result"
    decode = read(decode_root, "report.json")
    assert host["completed"] and prefill["completed"] and decode["completed"]
    assert prefill["host_report_sha256"] == digest(prefill_host_path)
    assert host["physical_devices"] == decode["physical_devices"] == [2, 3]
    decode_arm = decode["arms"]["optimized"]
    config = dict(host["setup"])
    config["config"] = dict(config["config"], worker_cls=decode_arm["setup"]["config"]["worker_cls"])
    assert config == decode_arm["setup"]

    phase_prefill = []
    for chunk in range(1, 5):
        ranks = []
        for rank in (0, 1):
            info = prefill["traces"][f"rank{rank}/chunk{chunk}"]
            one = sample_trace(prefill_export / info["path"], info["sha256"], True, classify)
            c = one["counts"]
            assert c["QuantBatchMatmulV3"] == 96 and c["GroupedMatmulSwigluQuant"] == c["grouped_live"] == 48
            assert c.get("FusedInferAttentionScore", 0) == (48 if chunk < 4 else 0)
            assert c.get("token_prefill_carried", 0) == (0 if chunk < 4 else 48)
            assert c["hcom_allReduce_"] == 97 and c["hcom_allGather_"] == 1
            ranks.append(dict(one, rank=rank))
        kv = chunk * 8192
        phase_prefill.append({"kv_tokens": kv, "ranks": ranks, "kernel_ms": average(ranks, "kernel_ms"),
                              "non_hccl_device_union_ms": mean(x["union"]["device_union_ms"] for x in ranks),
                              "device_event_ms": mean(x["chunks"][chunk - 1]["device_ms"]
                                                      for x in host["prefill_events"]["workers"]),
                              "attention_event_ms": mean(x["sum_event_us"][str(kv)] / 1000
                                                         for x in host["prefill_lanes"]["attention"])})

    decode_frames = []
    for info in decode_arm["traces"]:
        sample = sample_trace(decode_root / info["path"], info["sha256"], False, classify)
        assert sample["counts"]["hcom_allReduce_"] == 97 and sample["counts"]["hcom_allGather_"] == 1
        decode_frames.append(dict(sample, rank=info["rank"], step=info["step"]))
    decode_ms = average(decode_frames, "kernel_ms")
    prefill_ms = {key: sum(chunk["kernel_ms"].get(key, 0) for chunk in phase_prefill)
                  for key in sorted(set().union(*(chunk["kernel_ms"] for chunk in phase_prefill)))}
    d_matmul = sum(decode_ms[k] for k in ("qkv_projection", "output_projection", "down_projection",
                   "gate_up_and_swiglu_quant", "router_matmul", "lm_head_matmul"))
    d_nonlinear = sum(decode_ms[key] for key in ("qkv_input_rms", "qk_norm_and_rope", "residual_and_norm",
                                                "gate_up_triton_epilogue"))
    steady_decode_steps = host["setup"]["output_tokens"] - 1
    budget = {
        "prefill_light_events_ms": sum(row["device_event_ms"] for row in phase_prefill),
        "prefill_attention_lane_ms": sum(row["attention_event_ms"] for row in phase_prefill),
        "prefill_projection_path_ms": sum(prefill_ms[k] for k in MAJOR_MATMUL),
        "prefill_explicit_norm_rope_ms": prefill_ms["rms_and_residual"] + prefill_ms["qk_norm_rope"],
        "prefill_non_hccl_device_union_ms": sum(row["non_hccl_device_union_ms"] for row in phase_prefill),
        "decode_light_step_ms": mean(x["step_avg_ms"] for x in decode_arm["events_by_rank"]),
        "decode_non_hccl_device_union_ms_per_sample": mean(x["union"]["device_union_ms"] for x in decode_frames),
        "decode_paged_attention_ms_per_step": decode_ms["paged_attention"],
        "decode_projection_ms_per_step": d_matmul,
        "decode_norm_rope_and_swiglu_epilogue_ms_per_step": d_nonlinear,
        "decode_steps": steady_decode_steps,
        "estimated_attention_ms_request": sum(row["attention_event_ms"] for row in phase_prefill)
            + steady_decode_steps * decode_ms["paged_attention"],
        "estimated_projection_ms_request": sum(prefill_ms[k] for k in MAJOR_MATMUL) + steady_decode_steps * d_matmul,
        "estimated_visible_nonlinear_ms_request": prefill_ms["rms_and_residual"] + prefill_ms["qk_norm_rope"]
            + steady_decode_steps * d_nonlinear,
    }
    result = {"completed": True, "config": host["setup"], "physical_devices": host["physical_devices"],
              "new_hot_medians": host["hot_medians"], "prior_decode_run_hot_medians": decode_arm["hot_medians"],
              "host_scheduler_us": host["scheduler_us"], "heavy_profiler_prefill_s": host["prefill_raw"]["request"]["prefill_s"],
              "prefill": phase_prefill, "prefill_kernel_ms": prefill_ms, "decode": decode_frames,
              "decode_kernel_ms_per_step": decode_ms, "budget": budget,
              "sha256": {"prefill_host": digest(prefill_host_path), "decode_report": digest(decode_root / "report.json"),
                         "prefill_inventory": digest(prefill_export / "inventory.json")}}
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("FLAGOS_W8A8_ATTRIBUTION", json.dumps(budget), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
