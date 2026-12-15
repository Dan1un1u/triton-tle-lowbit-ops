"""Replay the archived 910C Qwen3 request in vLLM on one BI-V150 board."""

import argparse
import hashlib
import json
import os
import random
import statistics
import struct
import time
from pathlib import Path

from qwen3_int8.bench_e2e import validate_model


if __name__ == "bench_vllm_graph_32k":
    portable = os.environ.get("FLAGOS_T150_PORTABLE") == "1"
    if portable:
        from vllm_t150_portable import install

        install(os.environ.get("FLAGOS_T150_PREFILL_TILE", "32x64"))
    elif attention := os.environ.get("FLAGOS_T150_ATTENTION"):
        from vllm_t150_attention import install

        install(attention)
    if os.environ.get("FLAGOS_T150_FLOAT_MOE") == "1":
        from vllm_t150_ixformer import install_float_moe

        install_float_moe()
    if os.environ.get("FLAGOS_T150_IXFORMER") == "1":
        from vllm_t150_ixformer import install

        install(shared_gemm=os.environ.get("FLAGOS_T150_SHARED_GEMM") == "1",
                verify_shared_gemm=os.environ.get("FLAGOS_T150_VERIFY") == "1", portable=portable)


INPUT_TOKENS = 32768
OUTPUT_TOKENS = 128
BLOCK_SIZE = 128
PREFILL_CHUNK = 8192
INPUT_HASH = "e73d5c2e0b7ef8ce5af3ddeaae40903b87e330b164ff029cfe2c35493d909432"
OUTPUT_HASH = "cf938f7a6e21ea9b54173c7f8e14f031d94f983f5c931e7dd4364ec466bc045e"
METRICS = ("prefill_s", "decode_s", "wall_s", "ttft_s", "tpot_ms")


def token_hash(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def workload(path):
    rng = random.Random(20261129)
    ids = [rng.randrange(1024, 16384) for _ in range(INPUT_TOKENS)]
    trajectory = json.loads(path.read_text())
    output = trajectory["tokens"]
    if token_hash(ids) != INPUT_HASH or trajectory["input_sha256"] != INPUT_HASH:
        raise ValueError("the prompt differs from the frozen 910C benchmark")
    if len(output) != OUTPUT_TOKENS or token_hash(output) != OUTPUT_HASH or trajectory["sha256"] != OUTPUT_HASH:
        raise ValueError("the decode trajectory differs from the frozen 910C benchmark")
    return ids, output


class FixedOutputTokens:
    def __init__(self, runner, tokens):
        import torch

        self.runner = runner
        self.original = runner._sample
        self.tokens = {
            dtype: torch.tensor(tokens, dtype=dtype, device=runner.device)
            for dtype in (torch.int32, torch.int64)
        }
        self.index = None

    def begin(self):
        self.index = 0

    def finish(self):
        replaced = self.index
        self.index = None
        return replaced

    def __call__(self, logits, spec_decode_metadata):
        result = self.original(logits, spec_decode_metadata)
        # vLLM 0.24 can invoke the sampler for intermediate prefill chunks.
        if self.index is None or self.runner.discard_request_mask.np[0]:
            return result
        sampled = result.sampled_token_ids
        if (spec_decode_metadata is not None or result.logprobs_tensors is not None
                or sampled.numel() != 1 or self.index >= OUTPUT_TOKENS):
            raise RuntimeError(f"unexpected sampler output at token {self.index}: {sampled.shape}")
        result.sampled_token_ids = self.tokens[sampled.dtype][self.index:self.index + 1].view_as(sampled)
        self.index += 1
        return result


class GraphReplayWorker:
    def flagos_install_graph_replay_check(self, tokens):
        import torch

        self.flagos_fixed_decode = FixedOutputTokens(self.model_runner, tokens)
        self.model_runner._sample = self.flagos_fixed_decode
        self.flagos_graph_replays = 0
        self.flagos_prefill_profiler = None
        self.flagos_prefill_trace_finished = False
        self.flagos_trace_decode = False
        replay = torch.cuda.CUDAGraph.replay

        def counted(graph):
            if self.flagos_prefill_profiler is not None and not self.flagos_prefill_trace_finished:
                if self.flagos_trace_decode:
                    torch.cuda.synchronize()
                    with torch.profiler.record_function("FLAGOS_T150_DECODE_BEGIN"):
                        pass
                else:
                    self.flagos_prefill_profiler.stop()
                self.flagos_prefill_trace_finished = True
            replay(graph)
            self.flagos_graph_replays += 1

        torch.cuda.CUDAGraph.replay = counted
        return self.rank

    def flagos_begin_graph_request(self):
        self.flagos_graph_replays = 0
        self.flagos_fixed_decode.begin()
        if os.environ.get("FLAGOS_T150_PORTABLE") == "1":
            from vllm_t150_portable import begin_request

            begin_request()
        if os.environ.get("FLAGOS_T150_VERIFY") == "1":
            from vllm_t150_ixformer import enable_prefill_verification

            enable_prefill_verification()
        return self.rank

    def flagos_finish_graph_request(self):
        report = {
            "rank": self.rank,
            "replaced": self.flagos_fixed_decode.finish(),
            "graph_replays": self.flagos_graph_replays,
        }
        if os.environ.get("FLAGOS_T150_PORTABLE") == "1":
            from vllm_t150_portable import finish_request

            if coverage := finish_request():
                report["portable_coverage"] = coverage
        if os.environ.get("FLAGOS_PREFILL_RECORD_GUARD") == "1":
            from qwen3_int8.t150_prefill_attention import take_guard_observations
            report["prefill_domain_guard"] = take_guard_observations()
            from qwen3_int8.t150_prefill_attention import SOURCE_SHA256
            report["prefill_source_sha256"] = SOURCE_SHA256
        return report

    def flagos_start_prefill_trace(self, include_decode=False):
        import torch

        self.flagos_trace_decode = include_decode
        self.flagos_prefill_trace_finished = False
        self.flagos_prefill_profiler = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        )
        self.flagos_prefill_profiler.start()

    def flagos_export_prefill_trace(self, path):
        if not self.flagos_prefill_trace_finished:
            raise RuntimeError("a decode replay did not mark the end of prefill")
        if self.flagos_trace_decode:
            self.flagos_prefill_profiler.stop()
        target=Path(path)
        target=target.with_stem(f"{target.stem}-rank{self.rank}")
        self.flagos_prefill_profiler.export_chrome_trace(str(target))
        self.flagos_prefill_profiler = None

    def flagos_verify_shared_projection(self):
        from vllm_t150_ixformer import verify_projection

        return {"rank": self.rank, **verify_projection()}


def measure(engine, ids, output, sampler, index):
    ranks = engine.collective_rpc("flagos_begin_graph_request", timeout=60)
    if sorted(ranks) != [0, 1]:
        raise RuntimeError(f"unexpected tensor parallel ranks: {ranks}")
    start = time.monotonic()
    response, = engine.generate([{"prompt_token_ids": ids}], sampler, use_tqdm=False)
    wall = time.monotonic() - start
    workers = engine.collective_rpc("flagos_finish_graph_request", timeout=60)
    result, = response.outputs
    if not response.finished or response.num_cached_tokens != 0 or response.prompt_token_ids != ids:
        raise RuntimeError("request was incomplete or reused a prefix")
    if list(result.token_ids) != output:
        raise RuntimeError("generated tokens differ from the fixed 910C trajectory")
    if sorted(worker["rank"] for worker in workers) != [0, 1]:
        raise RuntimeError(f"missing graph counters: {workers}")
    replaced = {worker["replaced"] for worker in workers}
    if OUTPUT_TOKENS not in replaced or not replaced <= {0, OUTPUT_TOKENS}:
        raise RuntimeError(f"unexpected fixed sampler counts: {workers}")
    if any(worker["graph_replays"] != OUTPUT_TOKENS - 1 for worker in workers):
        raise RuntimeError(f"expected one decode graph replay per post-prefill token: {workers}")
    metrics = response.metrics
    if metrics is None or metrics.is_corrupted or metrics.scheduled_ts <= 0:
        raise RuntimeError("vLLM returned invalid scheduler timing")
    prefill = metrics.first_token_ts - metrics.scheduled_ts
    decode = metrics.last_token_ts - metrics.first_token_ts
    if min(prefill, decode, wall, metrics.first_token_latency) <= 0:
        raise RuntimeError("vLLM returned a nonpositive timing")
    return {
        "round": index,
        "prefill_s": prefill,
        "decode_s": decode,
        "wall_s": wall,
        "ttft_s": metrics.first_token_latency,
        "tpot_ms": 1000 * decode / (OUTPUT_TOKENS - 1),
        "output_token_sha256": OUTPUT_HASH,
        "workers": workers,
    }


def save(path, record):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(record, indent=2) + "\n")
    partial.replace(path)


def main():
    from vllm import LLM, SamplingParams, __version__

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--trajectory", required=True, type=Path)
    parser.add_argument("--arm", required=True, choices=("bf16", "w8a8"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--kv-blocks", default=260, type=int)
    parser.add_argument("--compile-mode", type=int, choices=(0,))
    trace_args = parser.add_mutually_exclusive_group()
    trace_args.add_argument("--prefill-trace", type=Path)
    trace_args.add_argument("--prefill-trace-after", type=Path)
    trace_args.add_argument("--request-trace-after", type=Path,
                            help="profile prefill and decode on an extra request after the timed samples")
    parser.add_argument("--warmup", default=2, type=int)
    parser.add_argument("--repeats", default=12, type=int)
    args = parser.parse_args()
    if args.output.exists() or args.repeats < 1 or args.warmup < 0:
        parser.error("use a new output path and positive repeat count")
    if args.kv_blocks * BLOCK_SIZE < INPUT_TOKENS + OUTPUT_TOKENS:
        parser.error("KV blocks cannot hold the fixed request")
    if args.prefill_trace and (args.repeats != 1 or args.prefill_trace.exists()):
        parser.error("prefill tracing needs one sample and a new trace path")
    trace_after = args.request_trace_after or args.prefill_trace_after
    if trace_after and trace_after.exists():
        parser.error("the additional trace needs its own new path")
    float_moe = os.environ.get("FLAGOS_T150_FLOAT_MOE") == "1"
    if float_moe and args.arm != "bf16":
        parser.error("the floating-point MoE backend requires the BF16 arm")
    shared_gemm = os.environ.get("FLAGOS_T150_SHARED_GEMM") == "1"
    verify_shared_gemm = os.environ.get("FLAGOS_T150_VERIFY") == "1"
    portable = os.environ.get("FLAGOS_T150_PORTABLE") == "1"
    if portable and (args.arm != "w8a8" or shared_gemm or os.environ.get("FLAGOS_T150_IXFORMER") != "1"):
        parser.error("the complete portable path uses the W8A8 checkpoint and routing binding")
    if shared_gemm and (args.arm != "w8a8" or os.environ.get("FLAGOS_T150_IXFORMER") != "1"):
        parser.error("the shared GEMM requires the ixFormer W8A8 arm")
    if verify_shared_gemm and (not shared_gemm or args.repeats != 1 or args.prefill_trace):
        parser.error("shared GEMM verification uses a separate one-request run")

    method = validate_model(args.model, "float" if args.arm == "bf16" else "int8")
    if args.arm == "w8a8" and method != "compressed-tensors":
        raise ValueError(f"unexpected Iluvatar W8A8 checkpoint format: {method}")
    ids, output = workload(args.trajectory)
    compilation = {"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]}
    if args.compile_mode is not None:
        compilation["mode"] = args.compile_mode
    options = dict(
        model=str(args.model), tokenizer=str(args.tokenizer),
        tensor_parallel_size=2, dtype="bfloat16", enforce_eager=False,
        max_model_len=INPUT_TOKENS + OUTPUT_TOKENS, max_num_batched_tokens=PREFILL_CHUNK,
        max_num_seqs=1, block_size=BLOCK_SIZE, enable_chunked_prefill=True, enable_prefix_caching=False,
        gpu_memory_utilization=0.97, num_gpu_blocks_override=args.kv_blocks,
        disable_log_stats=False, async_scheduling=True,
        compilation_config=compilation,
        worker_extension_cls="bench_vllm_graph_32k.GraphReplayWorker",
    )
    report = dict(
        completed=False, profiler=bool(args.prefill_trace), arm=args.arm, vllm=__version__, options=options,
        attention=os.environ.get("FLAGOS_T150_ATTENTION", "triton"),
        floating_moe="ixformer" if float_moe else None,
        quantized_backend="ixformer" if os.environ.get("FLAGOS_T150_IXFORMER") == "1" else None,
        shared_projection="model.layers.0.self_attn.o_proj" if shared_gemm else None,
        verify_shared_projection=verify_shared_gemm,
        portable=portable,
        prefill_attention_tile=os.environ.get("FLAGOS_T150_PREFILL_TILE", "32x64") if portable else None,
        input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS,
        input_token_sha256=INPUT_HASH, output_token_sha256=OUTPUT_HASH, warmup=[], samples=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    print("FLAGOS_GRAPH_SETUP", json.dumps(report), flush=True)
    engine = LLM(**options)
    config = engine.llm_engine.vllm_config
    graph_mode = config.compilation_config.cudagraph_mode.name
    if graph_mode != "FULL_DECODE_ONLY" or not config.scheduler_config.async_scheduling:
        raise RuntimeError(f"effective graph or scheduling config changed: {graph_mode}")
    report["effective_graph"] = graph_mode
    report["effective_kv_blocks"] = config.cache_config.num_gpu_blocks
    ranks = engine.collective_rpc("flagos_install_graph_replay_check", timeout=60, args=(output,))
    if sorted(ranks) != [0, 1]:
        raise RuntimeError(f"could not instrument both workers: {ranks}")
    save(args.output, report)
    sampler = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True)
    for stage, count in (("warmup", args.warmup), ("samples", args.repeats)):
        for index in range(count):
            if args.prefill_trace and stage == "samples":
                engine.collective_rpc("flagos_start_prefill_trace", timeout=60)
            sample = measure(engine, ids, output, sampler, index)
            if args.prefill_trace and stage == "samples":
                engine.collective_rpc("flagos_export_prefill_trace", timeout=120, args=(str(args.prefill_trace),))
            if verify_shared_gemm and stage == "samples":
                proof = engine.collective_rpc("flagos_verify_shared_projection", timeout=120)
                if sorted(worker["rank"] for worker in proof) != [0, 1]:
                    raise RuntimeError(f"missing shared projection results: {proof}")
                report["shared_projection_correctness"] = proof
            report[stage].append(sample)
            save(args.output, report)
            print("FLAGOS_GRAPH_SAMPLE", stage, json.dumps(sample), flush=True)
    report["median"] = {key: statistics.median(row[key] for row in report["samples"]) for key in METRICS}
    if trace_after:
        save(args.output, report)
        engine.collective_rpc("flagos_start_prefill_trace", timeout=60, args=(bool(args.request_trace_after),))
        report["profiled_request"] = measure(engine, ids, output, sampler, args.repeats)
        engine.collective_rpc("flagos_export_prefill_trace", timeout=120, args=(str(trace_after),))
    report["completed"] = True
    save(args.output, report)
    print("FLAGOS_GRAPH_RESULT", json.dumps(report["median"]), flush=True)


if __name__ == "__main__":
    main()
