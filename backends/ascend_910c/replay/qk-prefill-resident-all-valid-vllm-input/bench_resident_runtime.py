"""Check real 32K prefill dispatch and separate decode timing in one vLLM engine."""
import argparse
import json
from pathlib import Path
import random
from statistics import median
from time import monotonic

from vllm import LLM, SamplingParams

from bench_e2e import validate_model
from bench_packed_vllm import NEW_TOKENS, PREFILL_CHUNK, PROMPT_LEN, SEED, digest_tokens
from resident_runtime import ARMS, BINARIES, POOL


FIELDS = ("ttft_s", "prefill_s", "decode_s", "tpot_ms", "wall_s", "generation_tokens_per_s")


def request(engine, ids, sampler, arm, round_id, layers):
    before = engine.collective_rpc("flagos_resident_select", timeout=60, args=(arm,))
    print("FLAGOS_RESIDENT_REQUEST", arm, round_id, flush=True)
    begin = monotonic()
    response, = engine.generate([{"prompt_token_ids": ids}], sampler, use_tqdm=False)
    wall = monotonic() - begin
    after = engine.collective_rpc("flagos_resident_state", timeout=60)
    assert [s["rank"] for s in before] == [s["rank"] for s in after] == [0, 1]
    for start, end in zip(before, after):
        assert start["arm"] == end["arm"] == arm
        assert end["binary_sha256"] == BINARIES[arm][1]
        for name in ("final", "launched", "q_native"):
            assert end[name] - start[name] == layers, (arm, name, start, end)
        assert end["early"] - start["early"] == (PROMPT_LEN // PREFILL_CHUNK - 1) * layers
        expected_copies = (PROMPT_LEN // PREFILL_CHUNK) * layers if arm == "resident" else 0
        assert end["promoted"] - start["promoted"] == expected_copies
        if arm == "resident":
            assert end["pool_layers"] == layers
    output, = response.outputs
    assert response.finished and response.num_cached_tokens == 0 and response.prompt_token_ids == ids
    assert len(output.token_ids) == NEW_TOKENS
    stats = response.metrics
    assert stats and not stats.is_corrupted and stats.scheduled_ts > 0
    prefill = stats.first_token_ts - stats.scheduled_ts
    decode = stats.last_token_ts - stats.first_token_ts
    assert min(wall, prefill, decode, stats.first_token_latency) > 0
    row = dict(round=round_id, ttft_s=stats.first_token_latency, prefill_s=prefill,
               decode_s=decode, tpot_ms=1000 * decode / (NEW_TOKENS - 1), wall_s=wall,
               generation_tokens_per_s=NEW_TOKENS / wall,
               output_token_sha256=digest_tokens(output.token_ids), before=before, after=after)
    print("FLAGOS_RESIDENT_SAMPLE", arm, json.dumps(row), flush=True)
    return row


def run(output, rounds):
    model = Path("/models/int8")
    quantization = validate_model(model, "int8")
    layers = json.loads((model / "config.json").read_text())["num_hidden_layers"]
    assert layers == 48 and PROMPT_LEN == 32768 and PREFILL_CHUNK == 8192
    assert NEW_TOKENS == 128
    config = dict(model=str(model), tokenizer="/models/float", tensor_parallel_size=2,
                  dtype="bfloat16", enforce_eager=False, max_model_len=PROMPT_LEN + NEW_TOKENS,
                  max_num_batched_tokens=PREFILL_CHUNK, max_num_seqs=1, block_size=128,
                  enable_chunked_prefill=True, enable_prefix_caching=False,
                  gpu_memory_utilization=0.85, num_gpu_blocks_override=POOL,
                  worker_extension_cls="resident_runtime.ResidentBenchmarkWorker",
                  compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]},
                  disable_log_stats=False)
    if quantization == "ascend":
        config["quantization"] = quantization
    engine = LLM(**config)
    actual_graph = engine.llm_engine.vllm_config.compilation_config.cudagraph_mode.name
    assert actual_graph == "FULL_DECODE_ONLY"
    rng = random.Random(SEED)
    ids = [rng.randrange(1024, 16384) for _ in range(PROMPT_LEN)]
    sampler = SamplingParams(temperature=0, max_tokens=NEW_TOKENS, ignore_eos=True)
    report = {"config": config, "input_token_sha256": digest_tokens(ids), "graph": actual_graph,
              "input_tokens": PROMPT_LEN, "generation_tokens": NEW_TOKENS, "rounds": rounds,
              "layout": "canonical K remains available to decode; promotion of each chunk is timed",
              "warmup": {}, "samples": {arm: [] for arm in ARMS}, "order": []}
    for round_id in range(rounds + 1):
        order = ARMS if round_id % 2 == 0 else ARMS[::-1]
        report["order"].append(order)
        for arm in order:
            row = request(engine, ids, sampler, arm, round_id, layers)
            if round_id == 0:
                report["warmup"][arm] = row
            else:
                report["samples"][arm].append(row)
        output.with_suffix(".partial.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    outputs = {sample["output_token_sha256"] for samples in report["samples"].values() for sample in samples}
    outputs.update(row["output_token_sha256"] for row in report["warmup"].values())
    assert len(outputs) == 1, outputs
    report["medians"] = {arm: {field: median(row[field] for row in samples) for field in FIELDS}
                         for arm, samples in report["samples"].items()}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    assert args.rounds > 1
    run(args.output, args.rounds)
