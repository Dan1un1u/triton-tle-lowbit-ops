"""A/B of the actual MoE path in the two-rank 32K Qwen3 vLLM engine."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import struct
from time import monotonic

from vllm import LLM, SamplingParams


PROMPT_LEN, NEW_TOKENS, CHUNK, LAYERS = 32768, 128, 8192, 48
EXPECTED_INPUT = "e73d5c2e0b7ef8ce5af3ddeaae40903b87e330b164ff029cfe2c35493d909432"
TIMINGS = ("ttft_s", "prefill_s", "decode_s", "tpot_ms", "wall_s", "generation_tokens_per_s")
TARGET_CALLS = (PROMPT_LEN // CHUNK) * LAYERS


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def token_hash(tokens):
    return sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def request(engine, ids, sampler, arm, round_id):
    if arm != "original_bf16":
        engine.collective_rpc("flagos_moe_select", timeout=60, args=(arm,))
    print("FLAGOS_MOE_REQUEST", arm, round_id, flush=True)
    start = monotonic()
    response, = engine.generate([{"prompt_token_ids": ids}], sampler, use_tqdm=False)
    wall = monotonic() - start
    output, = response.outputs
    metrics = response.metrics
    assert response.finished and response.num_cached_tokens == 0 and response.prompt_token_ids == ids
    assert metrics and not metrics.is_corrupted and metrics.scheduled_ts > 0
    assert len(output.token_ids) == NEW_TOKENS
    prefill = metrics.first_token_ts - metrics.scheduled_ts
    decode = metrics.last_token_ts - metrics.first_token_ts
    assert min(prefill, decode, wall, metrics.first_token_latency) > 0
    stage = []
    if arm != "original_bf16":
        want_profile = arm.startswith("profile_")
        stage = engine.collective_rpc("flagos_moe_state", timeout=75, args=(want_profile,))
        assert sorted(entry["rank"] for entry in stage) == [0, 1]
        fused = arm in {"fused", "verify", "profile_fused"}
        for entry in stage:
            assert entry["eligible"] == TARGET_CALLS, (arm, entry)
            assert entry["sorted_dispatch"] == entry["fused_gmm2"] == entry["fused_combine"] == (
                TARGET_CALLS if fused else 0
            ), (arm, entry)
            assert entry["stock_gmm2"] == entry["stock_combine"] == (0 if fused else TARGET_CALLS)
            if fused:
                assert entry["cached_scales"] == LAYERS and entry["metadata_kernel_hash"]
            if arm == "verify":
                assert [check["ordinal"] for check in entry["checks"]] == [0, 95, 191]
                assert all(max(check["pytorch_relative_l2"], check["full_cann_relative_l2"]) < 0.01
                           for check in entry["checks"])
            if want_profile:
                assert all(len(values) == TARGET_CALLS for values in entry["stage_us"].values())
    row = dict(round=round_id, prefill_s=prefill, decode_s=decode, ttft_s=metrics.first_token_latency,
               tpot_ms=1000 * decode / (NEW_TOKENS - 1), wall_s=wall,
               generation_tokens_per_s=NEW_TOKENS / wall, output_token_sha256=token_hash(output.token_ids),
               workers=stage)
    print("FLAGOS_MOE_SAMPLE", arm, round_id, {key: round(row[key], 6) for key in TIMINGS},
          flush=True)
    return row, tuple(output.token_ids)


def stage_summary(result):
    return [{
        "rank": rank["rank"],
        "stage_median_us": {name: median(values) for name, values in rank["stage_us"].items()},
        "stage_sum_us": {name: sum(values) for name, values in rank["stage_us"].items()},
    } for rank in result["workers"]]


def run(output, model, rounds):
    path = Path("/models/float" if model == "bf16" else "/models/int8")
    config = json.loads((path / "config.json").read_bytes())
    expected = dict(model_type="qwen3_moe", hidden_size=2048, moe_intermediate_size=768,
                    num_hidden_layers=LAYERS, num_experts=128, num_experts_per_tok=8)
    assert all(config[k] == v for k, v in expected.items())
    cut = dict(model=str(path), tokenizer="/models/float", tensor_parallel_size=2,
               dtype="bfloat16", enforce_eager=False, max_model_len=PROMPT_LEN + NEW_TOKENS,
               max_num_batched_tokens=CHUNK, max_num_seqs=1, block_size=128,
               enable_chunked_prefill=True, enable_prefix_caching=False,
               gpu_memory_utilization=0.85, num_gpu_blocks_override=768,
               compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]},
               disable_log_stats=False)
    quant = (config.get("quantization_config") or {}).get("quant_method")
    if model == "w8a8":
        if (path / "quant_model_description.json").is_file():
            cut["quantization"] = "ascend"
        else:
            assert quant == "compressed-tensors", quant
        cut["worker_extension_cls"] = "runtime_overlay.MoeBenchmarkWorker"
    else:
        assert quant is None and not (path / "quant_model_description.json").is_file()
    rng = random.Random(20261129)
    ids = [rng.randrange(1024, 16384) for _ in range(PROMPT_LEN)]
    assert token_hash(ids) == EXPECTED_INPUT
    engine = LLM(**cut)
    graph = engine.llm_engine.vllm_config.compilation_config.cudagraph_mode.name
    assert graph == "FULL_DECODE_ONLY", graph
    sampler = SamplingParams(temperature=0, max_tokens=NEW_TOKENS, ignore_eos=True)
    arms = ("stock", "fused") if model == "w8a8" else ("original_bf16",)
    report = {
        "model": str(path), "config": cut, "graph": graph, "input_tokens": PROMPT_LEN,
        "generation_tokens": NEW_TOKENS, "input_token_sha256": token_hash(ids),
        "prefill_chunk": CHUNK, "attention": "native vLLM-Ascend for all arms",
        "warmup": {}, "samples": {key: [] for key in arms}, "profiles": {}, "order": [],
    }
    outputs = {key: [] for key in arms}
    for round_id in range(rounds + 1):
        order = arms if round_id % 2 == 0 else arms[::-1]
        report["order"].append(order)
        for arm in order:
            row, tokens = request(engine, ids, sampler, arm, round_id)
            if round_id == 0:
                report["warmup"][arm] = row
            else:
                outputs[arm].append(tokens)
                report["samples"][arm].append(row)
            write(output.with_suffix(".partial.json"), report)
    report["medians"] = {arm: {name: median(item[name] for item in rows) for name in TIMINGS}
                         for arm, rows in report["samples"].items()}
    if model == "w8a8":
        report["same_generated_ids_by_round"] = [
            lhs == rhs for lhs, rhs in zip(outputs["stock"], outputs["fused"])
        ]
        report["first_differing_token_by_round"] = [
            next((i for i, (a, b) in enumerate(zip(lhs, rhs)) if a != b), None)
            for lhs, rhs in zip(outputs["stock"], outputs["fused"])
        ]
        report["fused_over_stock_speedup"] = {
            field: report["medians"]["stock"][field] / report["medians"]["fused"][field]
            for field in ("prefill_s", "decode_s", "wall_s", "ttft_s")
        }
        report["timing_completed"] = True
        write(output.with_suffix(".partial.json"), report)
        for arm in ("profile_stock", "profile_fused"):
            row, _ = request(engine, ids, sampler, arm, "stage-events")
            report["profiles"][arm] = {"request": row, "summary": stage_summary(row)}
            write(output.with_suffix(".partial.json"), report)
        row, _ = request(engine, ids, sampler, "verify", "independent-reference")
        report["verification"] = row
    report["timing_completed"] = True
    report["completed"] = True
    write(output, report)


def merge(out, w8a8_path, bf16_path):
    a, b = (json.loads(path.read_bytes()) for path in (w8a8_path, bf16_path))
    for key in ("input_token_sha256", "input_tokens", "generation_tokens", "graph", "prefill_chunk"):
        assert a[key] == b[key]
    assert a["completed"] and b["completed"]
    original = b["medians"]["original_bf16"]
    timings = dict(original_bf16=original, **a["medians"])
    ratios = {arm: {key: original[key] / medians[key] for key in ("prefill_s", "decode_s", "wall_s", "ttft_s")}
              for arm, medians in a["medians"].items()}
    write(out, dict(completed=True, input_token_sha256=a["input_token_sha256"], graph=a["graph"],
                    input_tokens=a["input_tokens"], generation_tokens=a["generation_tokens"],
                    medians=timings, speedups_vs_original_bf16=ratios,
                    full_model_1_5x_gate=ratios["fused"]["wall_s"] >= 1.5,
                    inputs_sha256={str(path.name): sha256(path.read_bytes()).hexdigest()
                                   for path in (w8a8_path, bf16_path)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=("w8a8", "bf16"))
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--merge", nargs=2, type=Path)
    opts = parser.parse_args()
    if opts.merge:
        merge(opts.output, *opts.merge)
    else:
        assert opts.model and opts.rounds >= 2
        run(opts.output, opts.model, opts.rounds)
