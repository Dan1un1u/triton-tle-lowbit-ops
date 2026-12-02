"""Use identical token IDs to measure prefill and decode in the pinned vLLM runtime."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import median
import struct
import time

from vllm import LLM, SamplingParams

from bench_e2e import validate_model


PROMPT_LEN, NEW_TOKENS, PREFILL_CHUNK = 32768, 128, 8192
ROUNDS = 3
SEED = 20261129


def digest_tokens(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def run(arm, destination):
    mode = "int8"
    model = Path("/models") / mode
    quantization = validate_model(model, mode)
    marker = os.environ.get("FLAGOS_BENCH_GUARD_MARKER")
    if marker:
        model_config = json.loads((model / "config.json").read_text())
        assert model_config["num_hidden_layers"] == int(os.environ["FLAGOS_BENCH_GUARD_LAYERS"])
        marker = Path(marker)
    config = dict(
        model=str(model), tokenizer="/models/float", tensor_parallel_size=2, dtype="bfloat16",
        enforce_eager=False, max_model_len=PROMPT_LEN + NEW_TOKENS,
        max_num_batched_tokens=PREFILL_CHUNK, max_num_seqs=1, block_size=128,
        enable_chunked_prefill=True, enable_prefix_caching=False, gpu_memory_utilization=0.85,
        compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]},
        disable_log_stats=False,
    )
    if quantization == "ascend":
        config["quantization"] = quantization
    runner = LLM(**config)
    actual_graph = runner.llm_engine.vllm_config.compilation_config.cudagraph_mode.name
    assert actual_graph == "FULL_DECODE_ONLY", actual_graph
    rng = random.Random(SEED)
    ids = [rng.randrange(1024, 16384) for _ in range(PROMPT_LEN)]
    sampling = SamplingParams(temperature=0, max_tokens=NEW_TOKENS, ignore_eos=True)
    results = []
    for sample in range(ROUNDS + 1):
        print("FLAGOS_RUNTIME_REQUEST", arm, sample, flush=True)
        observing = sample == 0 and marker is not None
        if observing:
            marker.touch(exist_ok=False)
        try:
            begin = time.monotonic()
            response, = runner.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)
            elapsed = time.monotonic() - begin
        finally:
            if observing:
                marker.unlink()
        output, = response.outputs
        assert response.finished and response.prompt_token_ids == ids
        assert len(output.token_ids) == NEW_TOKENS and response.num_cached_tokens == 0
        stats = response.metrics
        assert stats is not None and not stats.is_corrupted
        prefill = stats.first_token_ts - stats.scheduled_ts
        decode = stats.last_token_ts - stats.first_token_ts
        assert stats.scheduled_ts > 0 and elapsed > 0 and prefill > 0 and decode > 0
        assert stats.first_token_latency > 0
        measurement = {
            "round": sample, "ttft_s": stats.first_token_latency, "prefill_s": prefill,
            "decode_s": decode, "tpot_ms": 1000 * decode / (NEW_TOKENS - 1),
            "wall_s": elapsed, "output_tokens_per_s": NEW_TOKENS / elapsed,
            "output_token_sha256": digest_tokens(output.token_ids),
        }
        print("FLAGOS_RUNTIME_SAMPLE", arm, json.dumps(measurement), flush=True)
        results.append(measurement)
    fields = tuple(field for field in results[0] if field not in ("round", "output_token_sha256"))
    report = {
        "arm": arm, "model_config": mode, "quantization": quantization,
        "input_tokens": PROMPT_LEN, "output_tokens": NEW_TOKENS, "seed": SEED,
        "input_token_sha256": digest_tokens(ids),
        "config": config, "graph_mode": actual_graph, "prefix_cache_hits": 0,
        "warmup": results[0], "samples": results[1:],
        "medians": {field: median(item[field] for item in results[1:]) for field in fields},
    }
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("pair_fp16_w8a8", "carry_bf16_w8a8"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.arm, args.output)
