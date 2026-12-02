"""Matched 32K A/B while the existing native decode ACLGraph remains in use."""
import argparse
import json
from pathlib import Path
import random
from statistics import median

from vllm import LLM, SamplingParams

from bench_moe_32k import CHUNK, EXPECTED_INPUT, LAYERS, NEW_TOKENS, PROMPT_LEN, TIMINGS, request, token_hash, write


def check_attention(engine, ids, sampler, mode, round_id):
    engine.collective_rpc("flagos_hybrid_select", timeout=90, args=(mode,))
    row, tokens = request(engine, ids, sampler, "fused", round_id)
    profiled = mode.startswith("profile_")
    states = engine.collective_rpc("flagos_hybrid_state", timeout=90, args=(profiled,))
    assert sorted(item["rank"] for item in states) == [0, 1]
    enabled = mode not in ("native", "profile_native")
    from hybrid_attention import GUARD52_BINARY, ORIGINAL_BINARY, PHYSICAL_BINARY
    expected_sha = {"native": ORIGINAL_BINARY, "guard52": GUARD52_BINARY, "physical_v": PHYSICAL_BINARY}[
        mode.removeprefix("profile_").removeprefix("verify_")
    ]
    for state in states:
        assert state["native_early"] == 3 * LAYERS and state["layers"] == LAYERS
        expected = LAYERS if enabled else 0
        assert state["native_final"] == LAYERS - expected
        assert state["shadow_early"] == 3 * expected
        assert state["hybrid_final"] == state["launches"] == state["query_quant_launches"] == expected
        assert state["binary_sha256"] == expected_sha
        if enabled:
            assert state["sidecar_layers"] == LAYERS
        if profiled:
            assert all(len(values) == LAYERS for values in state["event_us"].values())
        if mode.removeprefix("profile_").removeprefix("verify_") == "physical_v":
            assert state["physical_value_layers"] == LAYERS and state["physical_value_bytes"] == LAYERS * 48 * 1024**2
        if mode == "verify_physical_v":
            assert len(state["checks"]) == 3
            assert all(item["native_final_cache_exact"] and item["physical_value_cache_exact"]
                       and item["k_scale_max_ulp"] <= 1 and item["v_scale_max_ulp"] == 0
                       and max(tile["same_precision_l2"] for tile in item["checks"]) < 0.01 for item in state["checks"])
    row["attention_workers"] = states
    print("FLAGOS_HYBRID_SAMPLE", mode, round_id, round(row["prefill_s"], 6), round(row["decode_s"], 6), flush=True)
    return row, tokens


def run(output, rounds):
    model = Path("/models/int8")
    options = dict(model=str(model), tokenizer="/models/float", tensor_parallel_size=2, dtype="bfloat16",
                   enforce_eager=False, max_model_len=PROMPT_LEN + NEW_TOKENS, max_num_batched_tokens=CHUNK,
                   max_num_seqs=1, block_size=128, enable_chunked_prefill=True, enable_prefix_caching=False,
                   gpu_memory_utilization=0.85, num_gpu_blocks_override=768, disable_log_stats=False,
                   worker_cls="decode_prefix_worker.DecodeProfileWorker",
                   worker_extension_cls="hybrid_attention.HybridBenchmarkWorker",
                   compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]})
    if (model / "quant_model_description.json").is_file():
        options["quantization"] = "ascend"
    rng = random.Random(20261129)
    ids = [rng.randrange(1024, 16384) for _ in range(PROMPT_LEN)]
    assert token_hash(ids) == EXPECTED_INPUT
    engine = LLM(**options)
    graph = engine.llm_engine.vllm_config.compilation_config.cudagraph_mode.name
    assert graph == "FULL_DECODE_ONLY"
    sampler = SamplingParams(temperature=0, max_tokens=NEW_TOKENS, ignore_eos=True)
    modes = ("native", "guard52", "physical_v")
    report = {
        "config": options, "input_token_sha256": token_hash(ids), "graph": graph, "input_tokens": PROMPT_LEN,
        "generation_tokens": NEW_TOKENS, "prefill_chunk": CHUNK, "rounds": rounds,
        "decode": "same captured native Attention ACLGraph, expert prefix list",
        "prefill_moe": "same fused down projection and routing combine",
        "samples": {mode: [] for mode in modes}, "warmup": {}, "profiles": {}, "order": [],
    }
    tokens = {mode: [] for mode in modes}
    for round_id in range(rounds + 1):
        step = round_id % len(modes)
        order = modes[step:] + modes[:step]
        report["order"].append(order)
        for mode in order:
            row, output_ids = check_attention(engine, ids, sampler, mode, round_id)
            if round_id == 0:
                report["warmup"][mode] = row
            else:
                report["samples"][mode].append(row)
                tokens[mode].append(output_ids)
            write(output.with_suffix(".partial.json"), report)
    report["medians"] = {mode: {metric: median(row[metric] for row in samples) for metric in TIMINGS}
                         for mode, samples in report["samples"].items()}
    report["same_generated_ids_by_round"] = {
        arm: [a == b for a, b in zip(tokens["native"], tokens[arm])] for arm in modes[1:]
    }
    report["first_differing_output_token"] = {
        arm: [next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
              for a, b in zip(tokens["native"], tokens[arm])] for arm in modes[1:]
    }
    report["timing_completed"] = True
    write(output.with_suffix(".partial.json"), report)
    for mode in ("profile_native", "profile_guard52", "profile_physical_v"):
        row, _ = check_attention(engine, ids, sampler, mode, "trace")
        report["profiles"][mode] = row
        write(output.with_suffix(".partial.json"), report)
    report["validation"], _ = check_attention(engine, ids, sampler, "verify_physical_v", "torch-reference")
    report["completed"] = True
    write(output, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    assert args.rounds >= 3
    run(args.output, args.rounds)
