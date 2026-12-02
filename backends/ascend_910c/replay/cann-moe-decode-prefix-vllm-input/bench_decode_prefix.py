"""Matched generated tokens and decode timing with and without explicit Cumsum."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import random
from statistics import median

from vllm import LLM, SamplingParams

from bench_moe_32k import CHUNK, EXPECTED_INPUT, NEW_TOKENS, PROMPT_LEN, TIMINGS, request, token_hash, write


def run(output, arm):
    assert (os.environ["FLAGOS_DECODE_PREFIX"] == "1") == (arm == "prefix")
    config = dict(model="/models/int8", tokenizer="/models/float", tensor_parallel_size=2, dtype="bfloat16",
                  enforce_eager=False, max_model_len=PROMPT_LEN + NEW_TOKENS, max_num_batched_tokens=CHUNK,
                  max_num_seqs=1, block_size=128, enable_chunked_prefill=True, enable_prefix_caching=False,
                  gpu_memory_utilization=0.85, num_gpu_blocks_override=768, disable_log_stats=False,
                  worker_cls="decode_prefix_worker.DecodeProfileWorker", worker_extension_cls="runtime_overlay.MoeBenchmarkWorker",
                  compilation_config={"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]})
    if Path("/models/int8/quant_model_description.json").is_file():
        config["quantization"] = "ascend"
    gen = random.Random(20261129)
    ids = [gen.randrange(1024, 16384) for _ in range(PROMPT_LEN)]
    assert token_hash(ids) == EXPECTED_INPUT
    engine = LLM(**config)
    graph = engine.llm_engine.vllm_config.compilation_config.cudagraph_mode.name
    assert graph == "FULL_DECODE_ONLY"
    sampler = SamplingParams(temperature=0, max_tokens=NEW_TOKENS, ignore_eos=True)
    report = {"arm": arm, "graph": graph, "input_token_sha256": token_hash(ids), "samples": [],
              "input_tokens": PROMPT_LEN, "generation_tokens": NEW_TOKENS, "prefill_chunk": CHUNK, "config": config}
    for run_id in range(4):
        row, _ = request(engine, ids, sampler, "fused", run_id)
        if run_id == 0:
            report["warmup"] = row
        else:
            report["samples"].append(row)
        write(output.with_suffix(".partial.json"), report)
    report["median"] = {key: median(row[key] for row in report["samples"]) for key in TIMINGS}
    report["timing_completed"] = True
    write(output, report)
    engine.collective_rpc("flagos_arm_decode_trace", timeout=60, args=(f"/result/{arm}-trace",))
    request(engine, ids, sampler, "fused", "decode_trace")
    results = engine.collective_rpc("flagos_decode_trace_state", timeout=90)
    assert sorted(row["rank"] for row in results) == [0, 1]
    report["trace"] = results
    write(output, report)
    report["trace_verified"] = all(
        result.get("kernel_types", {}).get("MoeInitRoutingCustom", 0) == 48
        and result.get("kernel_types", {}).get("GroupedMatmulSwigluQuant", 0) == 48
        and result.get("kernel_types", {}).get("Cumsum", 0) == (48 if arm == "counts" else 0)
        for result in results
    )
    report["completed"] = True
    write(output, report)


def merge(out, paths):
    a, b = (json.loads(path.read_bytes()) for path in paths)
    assert (a["arm"], b["arm"]) == ("counts", "prefix")
    for name in ("graph", "input_token_sha256", "input_tokens", "generation_tokens", "prefill_chunk", "config"):
        assert a[name] == b[name]
    assert a["completed"] and b["completed"]
    hashes = {row["output_token_sha256"] for report in (a, b) for row in report["samples"]}
    assert len(hashes) == 1, hashes
    write(out, {"completed": True, "graph": a["graph"], "input_token_sha256": a["input_token_sha256"],
                "input_tokens": a["input_tokens"], "generation_tokens": a["generation_tokens"],
                "medians": {result["arm"]: result["median"] for result in (a, b)},
                "speedup": {field: a["median"][field] / b["median"][field]
                            for field in ("prefill_s", "decode_s", "wall_s")},
                "output_token_sha256": hashes.pop(), "trace_verified": a["trace_verified"] and b["trace_verified"],
                "traces": {result["arm"]: result["trace"] for result in (a, b)},
                "inputs_sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in paths}})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--arm", choices=("counts", "prefix"))
    cli.add_argument("--merge", nargs=2, type=Path)
    args = cli.parse_args()
    if args.merge is not None:
        merge(args.output, args.merge)
    else:
        assert args.arm
        run(args.output, args.arm)
