"""Common request, model, and timing contract for the 910C end-to-end comparisons."""
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import median
import struct
from time import monotonic

from vllm import LLM, SamplingParams
import vllm


INPUT_TOKENS, OUTPUT_TOKENS, LAYERS = 32768, 128, 48
CHUNK = int(os.environ.get("FLAGOS_PREFILL_CHUNK", "8192"))
assert CHUNK in (8192, 16384, 32768)
EXPECTED_INPUT = "e73d5c2e0b7ef8ce5af3ddeaae40903b87e330b164ff029cfe2c35493d909432"
METRICS = ("prefill_s", "decode_s", "wall_s", "ttft_s", "tpot_ms", "generation_tokens_per_s")


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def token_hash(tokens):
    return sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def setup(model, *, worker_cls=None, worker_extension=None, scheduler_cls=None):
    path = Path("/models/float" if model == "bf16" else "/models/int8")
    config = json.loads((path / "config.json").read_text())
    expected = dict(model_type="qwen3_moe", hidden_size=2048, moe_intermediate_size=768,
                    num_hidden_layers=LAYERS, num_experts=128, num_experts_per_tok=8)
    assert all(config[k] == v for k, v in expected.items()), path
    options = dict(model=str(path), tokenizer="/models/float", tensor_parallel_size=2, dtype="bfloat16",
                   enforce_eager=False, max_model_len=INPUT_TOKENS + OUTPUT_TOKENS, max_num_batched_tokens=CHUNK,
                   max_num_seqs=1, block_size=128, enable_chunked_prefill=True, enable_prefix_caching=False,
                   gpu_memory_utilization=0.85, num_gpu_blocks_override=768, disable_log_stats=False,
                   compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]})
    method = (config.get("quantization_config") or {}).get("quant_method")
    if model == "w8a8":
        if (path / "quant_model_description.json").is_file():
            options["quantization"] = "ascend"
        else:
            assert method == "compressed-tensors", method
    else:
        assert method is None and not (path / "quant_model_description.json").is_file()
    if worker_cls:
        options["worker_cls"] = worker_cls
    if worker_extension:
        options["worker_extension_cls"] = worker_extension
    if scheduler_cls:
        options['scheduler_cls'] = scheduler_cls
    rng = random.Random(20261129)
    ids = [rng.randrange(1024, 16384) for _ in range(INPUT_TOKENS)]
    assert token_hash(ids) == EXPECTED_INPUT
    engine = LLM(**options)
    cudagraph = engine.llm_engine.vllm_config.compilation_config.cudagraph_mode.name
    assert cudagraph == "FULL_DECODE_ONLY", cudagraph
    sampler = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True)
    versions = {"vllm": vllm.__version__}
    manifest = path / "model.safetensors.index.json"
    setup_report = dict(config=options, graph=cudagraph, input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS,
                        input_token_sha256=token_hash(ids), prefill_chunk=CHUNK, versions=versions,
                        model_config_sha256=sha256((path / "config.json").read_bytes()).hexdigest(),
                        checkpoint_index_sha256=sha256(manifest.read_bytes()).hexdigest(),
                        decode_prefix=os.environ.get("FLAGOS_DECODE_PREFIX", "0") == "1")
    return engine, ids, sampler, setup_report


def request(engine, ids, sampler, arm, round_id):
    print("FLAGOS_E2E_REQUEST", arm, round_id, flush=True)
    start = monotonic()
    response, = engine.generate([{"prompt_token_ids": ids}], sampler, use_tqdm=False)
    wall = monotonic() - start
    result, = response.outputs
    metrics = response.metrics
    assert response.finished and response.num_cached_tokens == 0 and response.prompt_token_ids == ids
    assert metrics and not metrics.is_corrupted and metrics.scheduled_ts > 0
    output = tuple(result.token_ids)
    assert len(output) == OUTPUT_TOKENS
    prefill = metrics.first_token_ts - metrics.scheduled_ts
    decode = metrics.last_token_ts - metrics.first_token_ts
    assert min(prefill, decode, wall, metrics.first_token_latency) > 0
    row = dict(round=round_id, prefill_s=prefill, decode_s=decode, wall_s=wall,
               ttft_s=metrics.first_token_latency, tpot_ms=1000 * decode / (OUTPUT_TOKENS - 1),
               generation_tokens_per_s=OUTPUT_TOKENS / wall, output_token_sha256=token_hash(output))
    print("FLAGOS_E2E_SAMPLE", arm, round_id, {field: round(row[field], 6) for field in METRICS}, flush=True)
    return row, output


def medians(rows):
    return {field: median(row[field] for row in rows) for field in METRICS}
