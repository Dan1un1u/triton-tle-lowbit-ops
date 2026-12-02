"""Attribute 32K request time to the paging and MoE changes in one vLLM engine."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from e2e_bench_common import CHUNK, INPUT_TOKENS, LAYERS, METRICS, medians, request, setup, write


MODES = {
    "stock_prefill": ("native", "stock"),
    "cann_fused": ("native", "fused"),
    "attention": ("physical_v", "fused"),
    "gemm": ("native", "tle"),
    "combined": ("physical_v", "tle"),
}
PREFILL_MOE_CALLS = (INPUT_TOKENS // CHUNK) * LAYERS


def one_request(engine, ids, sampler, name, attention, moe, round_id):
    from hybrid_attention import ORIGINAL_BINARY, PHYSICAL_BINARY
    from tle_moe_runtime import ARM, BINARIES

    engine.collective_rpc("flagos_hybrid_select", timeout=90, args=(attention,))
    engine.collective_rpc("flagos_moe_select", timeout=90, args=(moe,))
    row, output = request(engine, ids, sampler, name, round_id)
    profile_attn, profile_moe = attention.startswith("profile_"), moe.startswith("profile_")
    attn_states = engine.collective_rpc("flagos_hybrid_state", timeout=90, args=(profile_attn,))
    moe_states = engine.collective_rpc("flagos_moe_state", timeout=90, args=(profile_moe,))
    assert sorted(state["rank"] for state in attn_states) == [0, 1]
    assert sorted(state["rank"] for state in moe_states) == [0, 1]
    active_attention = attention.endswith("physical_v")
    for state in attn_states:
        dispatched = LAYERS if active_attention else 0
        assert state["native_early"] == 3 * LAYERS and state["layers"] == LAYERS, state
        assert state["native_final"] == LAYERS - dispatched and state["shadow_early"] == 3 * dispatched, state
        assert state["hybrid_final"] == state["launches"] == state["query_quant_launches"] == dispatched, state
        assert state["binary_sha256"] == (PHYSICAL_BINARY if active_attention else ORIGINAL_BINARY)
        if active_attention:
            assert state["sidecar_layers"] == state["physical_value_layers"] == LAYERS
        if profile_attn:
            assert state["event_us"] and all(len(vals) == LAYERS for vals in state["event_us"].values())
        if attention == "verify_physical_v":
            assert len(state["checks"]) == 3
            assert all(check["native_final_cache_exact"] and check["physical_value_cache_exact"]
                       and check["k_scale_max_ulp"] <= 1 and check["v_scale_max_ulp"] == 0
                       and max(tile["same_precision_l2"] for tile in check["checks"]) < 0.01
                       for check in state["checks"])
    active_tle = moe.endswith("tle")
    active_fused = moe != "stock"
    for state in moe_states:
        assert state["mode"] == moe and state["eligible"] == PREFILL_MOE_CALLS, (moe, state)
        expected = PREFILL_MOE_CALLS if active_fused else 0
        assert state["sorted_dispatch"] == state["fused_gmm2"] == state["fused_combine"] == expected, state
        assert state["stock_gmm2"] == state["stock_combine"] == PREFILL_MOE_CALLS - expected, state
        assert state["tle_gmm2"] == (PREFILL_MOE_CALLS if active_tle else 0), state
        if active_tle:
            assert state["tle_binary_sha256"] == BINARIES[ARM] and state["tle_packed_layers"] == LAYERS
        if profile_moe:
            assert all(len(vals) == PREFILL_MOE_CALLS for vals in state["stage_us"].values())
        if moe == "verify_tle":
            assert [check["ordinal"] for check in state["checks"]] == [0, 95, 191]
            assert [check["reference_tokens"] for check in state["checks"]] == [8192, 6, 6]
            assert all(max(check["relative_l2"], check["full_cann_relative_l2"]) < 0.01
                       for check in state["checks"])
    row.update(attention_workers=attn_states, moe_workers=moe_states)
    return row, output


def summarize_profile(row):
    summary = {"attention": [], "moe": []}
    for state in row["attention_workers"]:
        summary["attention"].append(dict(
            rank=state["rank"], launches=state["launches"], median_event_us=state["median_event_us"],
            sum_event_us={lane: sum(values) for lane, values in state["event_us"].items()}))
    for state in row["moe_workers"]:
        summary["moe"].append(dict(
            rank=state["rank"], tle_launches=state["tle_gmm2"], fused_launches=state["fused_gmm2"],
            median_stage_us={stage: median(values) for stage, values in state["stage_us"].items()},
            sum_stage_us={stage: sum(values) for stage, values in state["stage_us"].items()}))
    return summary


def first_mismatch(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)


def run(output, rounds):
    engine, ids, sampler, config = setup("w8a8", worker_cls="decode_prefix_worker.DecodeProfileWorker",
                                         worker_extension="tle_moe_runtime.CombinedBenchmarkWorker")
    assert config["decode_prefix"]
    modes = tuple(MODES)
    report = {"setup": config, "rounds": rounds, "modes": MODES, "samples": {name: [] for name in modes},
              "warmup": {}, "order": [], "profiles": {}}
    token_ids = {name: [] for name in modes}
    partial = output.with_suffix(".partial.json")
    for round_id in range(rounds + 1):
        shift = (round_id - 1) % len(modes) if round_id > 0 else 0
        order = modes[shift:] + modes[:shift]
        report["order"].append(order)
        for name in order:
            row, tokens = one_request(engine, ids, sampler, name, *MODES[name], round_id)
            if round_id == 0:
                report["warmup"][name] = row
            else:
                report["samples"][name].append(row)
                token_ids[name].append(tokens)
            write(partial, report)
    report["medians"] = {name: medians(rows) for name, rows in report["samples"].items()}
    report["first_mismatch_vs_stock_prefill"] = {
        name: [first_mismatch(a, b) for a, b in zip(token_ids["stock_prefill"], token_ids[name])]
        for name in modes
    }
    report["timing_completed"] = True
    write(partial, report)
    profiles = {}
    for name, attention, moe in (
        ("cann_fused", "profile_native", "profile_fused"),
        ("attention", "profile_physical_v", "profile_fused"),
        ("gemm", "profile_native", "profile_tle"),
        ("combined", "profile_physical_v", "profile_tle"),
    ):
        profile, _ = one_request(engine, ids, sampler, name, attention, moe, "stage-events")
        profiles[name] = profile
        report["profiles"][name] = summarize_profile(profile)
        write(output.with_name("stage-events.json"), profiles)
        write(partial, report)
    report["verification"], _ = one_request(engine, ids, sampler, "combined", "verify_physical_v",
                                              "verify_tle", "independent-reference")
    report["completed"] = True
    write(output, report)


def merge(output, matrix_file, bf16_file, native_file):
    paths = (matrix_file, bf16_file, native_file)
    matrix, bf16, native = [json.loads(path.read_bytes()) for path in paths]
    models = (matrix, bf16, native)
    setup_keys = ("graph", "input_tokens", "output_tokens", "input_token_sha256", "prefill_chunk", "versions")
    option_keys = ("tokenizer", "tensor_parallel_size", "dtype", "enforce_eager", "max_model_len",
                   "max_num_batched_tokens", "max_num_seqs", "block_size", "enable_chunked_prefill",
                   "enable_prefix_caching", "gpu_memory_utilization", "num_gpu_blocks_override", "compilation_config")
    assert all(report["completed"] for report in models)
    assert all(report["rounds"] == matrix["rounds"] for report in models)
    for report in models:
        assert all(report["setup"][key] == matrix["setup"][key] for key in setup_keys)
        assert all(report["setup"]["config"][key] == matrix["setup"]["config"][key] for key in option_keys)
    assert matrix["setup"]["decode_prefix"] and not native["setup"]["decode_prefix"]
    for key in ("model_config_sha256", "checkpoint_index_sha256"):
        assert native["setup"][key] == matrix["setup"][key]
    table = {"original_bf16": bf16["medians"], "native_w8a8": native["medians"], **matrix["medians"]}
    speedups = {}
    for baseline in ("original_bf16", "native_w8a8", "stock_prefill", "cann_fused"):
        speedups[baseline] = {
            name: {field: table[baseline][field] / row[field] for field in ("prefill_s", "decode_s", "wall_s", "ttft_s")}
            for name, row in matrix["medians"].items()
        }
    same_output_as_native = [
        ref["output_token_sha256"] == combined["output_token_sha256"]
        for ref, combined in zip(native["samples"], matrix["samples"]["combined"])
    ]
    paired_vs_cann_fused = {
        name: {field: [
            control[field] - arm[field]
            for control, arm in zip(matrix["samples"]["cann_fused"], matrix["samples"][name])
        ] for field in ("prefill_s", "decode_s", "wall_s")}
        for name in ("attention", "gemm", "combined")
    }
    report = {
        "completed": True, "setup": matrix["setup"], "rounds": matrix["rounds"], "medians": table,
        "speedups": speedups, "end_to_end_1_5x_vs_bf16": speedups["original_bf16"]["combined"]["wall_s"] >= 1.5,
        "same_combined_output_as_native_w8a8": same_output_as_native,
        "first_mismatch_vs_stock_prefill": matrix["first_mismatch_vs_stock_prefill"],
        "paired_vs_cann_fused_saved_s": paired_vs_cann_fused,
        "profiles": matrix["profiles"], "verification": matrix["verification"],
        "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths},
    }
    write(output, report)
    print("FLAGOS_E2E_RESULT", {name: {key: round(value, 6) for key, value in stats.items()}
                                for name, stats in table.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--merge", nargs=3, type=Path)
    args = parser.parse_args()
    if args.merge:
        merge(args.output, *args.merge)
    else:
        assert args.rounds >= 3
        run(args.output, args.rounds)
