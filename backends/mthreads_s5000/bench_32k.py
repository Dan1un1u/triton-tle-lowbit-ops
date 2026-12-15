"""Replay the frozen Qwen3 workload on one S5000 and audit the native vLLM path."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import statistics
import time

official_image = os.environ.get(
    "FLAGOS_S5000_OFFICIAL_IMAGE", os.environ.get("FLAGOS_S5000_OFFICIAL_BF16", "0")
) == "1"
if not official_image:
    import torchada

import torch

from qwen3_int8.bench_e2e import validate_model
from qwen3_int8.bench_vllm_graph_32k import (
    INPUT_HASH,
    INPUT_TOKENS,
    METRICS,
    OUTPUT_HASH,
    OUTPUT_TOKENS,
    PREFILL_CHUNK,
    FixedOutputTokens,
    save,
    workload,
)

if not official_image:
    from vllm.compilation import cuda_graph

    _original_output_reference = cuda_graph.weak_ref_tensors

    def _output_reference(value):
        # The reused FlagOS image's C++ weak references accept CUDA tensors only.
        if isinstance(value, torch.Tensor) and value.device.type == "musa":
            return value
        if isinstance(value, list):
            return [_output_reference(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_output_reference(item) for item in value)
        return _original_output_reference(value)

    cuda_graph.weak_ref_tensors = _output_reference
shared_runtime = None
shared_mode = os.environ.get("FLAGOS_S5000_SHARED", "0")
indexed_moe_decode = os.environ.get("FLAGOS_S5000_INDEXED_MOE_DECODE") == "1"
tme_prefill = os.environ.get("FLAGOS_S5000_TME_PREFILL") == "1"
if shared_mode in ("1", "attention"):
    from backends.mthreads_s5000 import portable_runtime as shared_runtime

    shared_runtime.install(official_image, attention_only=shared_mode == "attention",
                           indexed_moe_decode=indexed_moe_decode, tme_prefill=tme_prefill)
vendor_int8 = os.environ.get("FLAGOS_S5000_VENDOR_INT8") == "1"
if vendor_int8:
    from backends.mthreads_s5000 import vendor_int8_runtime

    vendor_int8_runtime.install()


class GraphReplayWorker:
    def install_replay_audit(self, tokens):
        import torch

        self.fixed_decode = FixedOutputTokens(self.model_runner, tokens)
        self.model_runner._sample = self.fixed_decode
        self.replays = 0
        self.flagos_profile = None
        self.in_replay = False
        self.saw_decode_marker = False

        def instrument(replay):
            def counted(graph, *args, **kwargs):
                if self.in_replay:
                    return replay(graph, *args, **kwargs)
                if self.flagos_profile is not None and not self.saw_decode_marker:
                    torch.musa.synchronize()
                    with torch.profiler.record_function("FLAGOS_S5000_DECODE_BEGIN"):
                        pass
                    self.saw_decode_marker = True
                self.in_replay = True
                try:
                    result = replay(graph, *args, **kwargs)
                finally:
                    self.in_replay = False
                self.replays += 1
                return result

            return counted

        graph_types = {torch.cuda.CUDAGraph}
        for name in ("MUSAGraph", "CUDAGraph"):
            graph_type = getattr(torch.musa, name, None)
            if graph_type is not None:
                graph_types.add(graph_type)
        for graph_type in graph_types:
            graph_type.replay = instrument(graph_type.replay)

        methods, schemes, linear_kernels, attention = Counter(), Counter(), Counter(), Counter()
        for module in self.model_runner.model.modules():
            if method := getattr(module, "quant_method", None):
                methods[type(method).__name__] += 1
            if scheme := getattr(module, "scheme", None):
                schemes[type(scheme).__name__] += 1
                if kernel := getattr(scheme, "kernel", None):
                    linear_kernels[type(kernel).__name__] += 1
            if impl := getattr(module, "impl", None):
                if hasattr(module, "kv_cache"):
                    attention[type(impl).__name__] += 1
        return {
            "rank": self.rank,
            "quant_methods": dict(methods),
            "linear_schemes": dict(schemes),
            "linear_kernels": dict(linear_kernels),
            "attention_impls": dict(attention),
            "graph_classes": sorted(graph_type.__name__ for graph_type in graph_types),
        }

    def select_history_anchor(self, enabled):
        from backends.mthreads_s5000 import native_prefill_experiment

        native_prefill_experiment.use_cached_anchor = enabled
        return native_prefill_experiment.use_cached_anchor

    def begin_fixed_request(self):
        self.replays = 0
        self.fixed_decode.begin()
        if shared_runtime is not None:
            from backends.mthreads_s5000 import native_prefill_experiment as native
            native.history_calls.clear()
            shared_runtime.begin_request()

    def finish_fixed_request(self):
        report = {"rank": self.rank, "replaced": self.fixed_decode.finish(), "graph_replays": self.replays}
        if shared_runtime is not None:
            from backends.mthreads_s5000 import native_prefill_experiment as native
            report["portable_coverage"] = shared_runtime.finish_request()
            report["attention_calls"] = native.history_calls.copy()
            report["attention_sha256"] = native.history_binaries.copy()
        return report

    def start_request_trace(self):
        import torch

        self.saw_decode_marker = False
        self.flagos_profile = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.PrivateUse1],
        )
        self.flagos_profile.start()
        with torch.profiler.record_function("FLAGOS_S5000_PREFILL_BEGIN"):
            pass

    def export_request_trace(self, path):
        import torch

        if not self.saw_decode_marker:
            raise RuntimeError("the profiled request did not reach a MUSA Decode graph")
        torch.musa.synchronize()
        with torch.profiler.record_function("FLAGOS_S5000_REQUEST_END"):
            pass
        self.flagos_profile.stop()
        self.flagos_profile.export_chrome_trace(path)
        self.flagos_profile = None


def measure(engine, ids, expected_tokens, sampler, index):
    engine.collective_rpc("begin_fixed_request", timeout=60)
    start = time.monotonic()
    response, = engine.generate([{"prompt_token_ids": ids}], sampler, use_tqdm=False)
    wall = time.monotonic() - start
    audit, = engine.collective_rpc("finish_fixed_request", timeout=60)
    expected_audit = {"rank": 0, "replaced": OUTPUT_TOKENS, "graph_replays": OUTPUT_TOKENS - 1}
    if any(audit[key] != value for key, value in expected_audit.items()):
        raise RuntimeError(f"unexpected sampler or graph replay counts: {audit}")
    if shared_runtime is not None:
        coverage = audit["portable_coverage"]
        common = ("kv_write", "attention_softmax")
        if shared_mode == "1":
            common += ("qkv", "o_proj", "gate_up", "swiglu", "down", "rmsnorm_int8")
        if any(coverage["prefill"].get(op, 0) < 192 or coverage["decode_capture"].get(op, 0) < 48
               for op in common):
            raise RuntimeError(f"incomplete shared operator dispatch: {coverage}")
        if indexed_moe_decode and coverage["decode_capture"].get("indexed_moe", 0) < 48:
            raise RuntimeError(f"incomplete indexed expert dispatch: {coverage}")
    result, = response.outputs
    if not response.finished or response.num_cached_tokens or response.prompt_token_ids != ids:
        raise RuntimeError("the request was incomplete or used prefix caching")
    if list(result.token_ids) != expected_tokens:
        raise RuntimeError("the output differs from the frozen 32K trajectory")
    metrics = response.metrics
    if metrics is None or metrics.is_corrupted or metrics.scheduled_ts <= 0:
        raise RuntimeError("invalid engine timings")
    prefill = metrics.first_token_ts - metrics.scheduled_ts
    decode = metrics.last_token_ts - metrics.first_token_ts
    if min(prefill, decode, wall, metrics.first_token_latency) <= 0:
        raise RuntimeError("nonpositive request timing")
    return {
        "round": index, "prefill_s": prefill, "decode_s": decode, "wall_s": wall,
        "ttft_s": metrics.first_token_latency, "tpot_ms": 1000 * decode / (OUTPUT_TOKENS - 1),
        "output_token_sha256": OUTPUT_HASH, "worker": audit,
    }


def main():
    from vllm import LLM, SamplingParams, __version__
    import triton

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("bf16", "bf16-shared-attention", "w8a8", "vendor-w8a8", "portable"), required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--compare-history-anchor", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--block-size", type=int, default=128)
    args = parser.parse_args()
    if args.output.exists() or (args.trace is not None and args.trace.exists()):
        parser.error("use an empty result directory")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("use nonnegative warmup and at least one timed request")
    expected_shared_mode = {"portable": "1", "bf16-shared-attention": "attention"}.get(args.arm, "0")
    if shared_mode != expected_shared_mode:
        parser.error("the enabled shared bindings do not match the selected arm")
    if (args.arm == "vendor-w8a8") != vendor_int8:
        parser.error("the stock INT8 dispatch adapter must be enabled only for vendor-w8a8")
    is_bf16 = args.arm in ("bf16", "bf16-shared-attention")
    quantization = validate_model(args.model, "float" if is_bf16 else "int8")
    if not is_bf16 and quantization != "compressed-tensors":
        parser.error("the W8A8 arms require the frozen INT8 checkpoint")
    ids, output = workload(args.trajectory)
    length = INPUT_TOKENS + OUTPUT_TOKENS
    options = {
        "model": str(args.model), "tokenizer": str(args.tokenizer),
        "tensor_parallel_size": 1, "dtype": "bfloat16", "enforce_eager": False,
        "max_model_len": length, "max_num_batched_tokens": PREFILL_CHUNK, "max_num_seqs": 1,
        "block_size": args.block_size, "enable_chunked_prefill": True, "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.95, "num_gpu_blocks_override": (length + args.block_size - 1) // args.block_size + 1,
        "disable_log_stats": False, "async_scheduling": True,
        "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1]},
        "worker_extension_cls": "backends.mthreads_s5000.bench_32k.GraphReplayWorker",
    }
    if official_image:
        backend = "TRITON_ATTN" if shared_runtime is not None else "FLASH_ATTN"
        options["attention_config"] = {"backend": backend}
    report = {
        "completed": False, "arm": args.arm, "vllm": __version__, "options": options,
        "torch": torch.__version__, "triton": triton.__version__,
        "requested_attention_backend": os.environ.get("VLLM_ATTENTION_BACKEND"),
        "physical_device": os.environ.get("MTHREADS_VISIBLE_DEVICES"),
        "official_release_image": official_image,
        "indexed_moe_decode": indexed_moe_decode,
        "tme_prefill": tme_prefill,
        "input_tokens": INPUT_TOKENS, "output_tokens": OUTPUT_TOKENS,
        "input_token_sha256": INPUT_HASH, "output_token_sha256": OUTPUT_HASH, "warmup": [], "samples": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, report)
    engine = LLM(**options)
    config = engine.llm_engine.vllm_config
    report["effective_graph"] = config.compilation_config.cudagraph_mode.name
    report["effective_async_scheduling"] = config.scheduler_config.async_scheduling
    report["effective_kv_blocks"] = config.cache_config.num_gpu_blocks
    if report["effective_graph"] != "FULL_DECODE_ONLY":
        raise RuntimeError(f"unexpected effective graph mode: {report['effective_graph']}")
    dispatch, = engine.collective_rpc("install_replay_audit", timeout=60, args=(output,))
    report["dispatch"] = dispatch
    save(args.output, report)
    if not is_bf16 and (
        not any("W8A8Int8" in name for name in dispatch["quant_methods"])
        or not any("W8A8Int8" in name for name in dispatch["linear_schemes"])
    ):
        raise RuntimeError(f"the W8A8 arm did not install INT8 expert and dense methods: {dispatch}")
    print("FLAGOS_S5000_DISPATCH", json.dumps(dispatch), flush=True)
    sampler = SamplingParams(temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True)
    if args.compare_history_anchor:
        variants = {"control": False, "cached_anchor": True}
        pattern = ("control", "cached_anchor", "cached_anchor", "control")

        def request(variant, index, trace=False):
            enabled, = engine.collective_rpc("select_history_anchor", timeout=60, args=(variants[variant],))
            if trace:
                engine.collective_rpc("start_request_trace", timeout=60)
            sample = measure(engine, ids, output, sampler, index)
            coverage = sample["worker"]["portable_coverage"]
            assert enabled == variants[variant]
            assert coverage["prefill"]["prefill_gate_shared_layout"] == 192, coverage
            assert coverage["decode_capture"]["decode_gate_shared_layout"] >= 48, coverage
            return sample

        report["timed_variants"] = {variant: [] for variant in variants}
        for stage, count in (("warmup", args.warmup), ("samples", args.repeats)):
            for index in range(count):
                variant = pattern[index % len(pattern)]
                sample = request(variant, index)
                group = report["warmup"] if stage == "warmup" else report["timed_variants"][variant]
                group.append(sample)
                save(args.output, report)
                print("FLAGOS_S5000_SAMPLE", stage, variant, json.dumps(sample), flush=True)
        report["medians_by_variant"] = {
            variant: {key: statistics.median(row[key] for row in rows) for key in METRICS}
            for variant, rows in report["timed_variants"].items()
        }
        report["samples"] = report["timed_variants"]["cached_anchor"]
        report["median"] = report["medians_by_variant"]["cached_anchor"]

        if args.trace is not None:
            report["variant_traces"] = {}
            report["profiled_variants"] = {}
            for variant, enabled in variants.items():
                trace_path = args.trace if enabled else args.trace.with_name("control-" + args.trace.name)
                sample = request(variant, args.repeats, trace=True)
                engine.collective_rpc("export_request_trace", timeout=180, args=(str(trace_path),))
                report["profiled_variants"][variant] = sample
                report["variant_traces"][variant] = str(trace_path)
                save(args.output, report)
            report["profiled_request"] = report["profiled_variants"]["cached_anchor"]
            report["trace"] = str(args.trace)
    else:
        for stage, count in (("warmup", args.warmup), ("samples", args.repeats)):
            for index in range(count):
                sample = measure(engine, ids, output, sampler, index)
                report[stage].append(sample)
                save(args.output, report)
                print("FLAGOS_S5000_SAMPLE", stage, json.dumps(sample), flush=True)
        report["median"] = {key: statistics.median(row[key] for row in report["samples"]) for key in METRICS}
        if args.trace is not None:
            save(args.output, report)
            engine.collective_rpc("start_request_trace", timeout=60)
            report["profiled_request"] = measure(engine, ids, output, sampler, args.repeats)
            engine.collective_rpc("export_request_trace", timeout=180, args=(str(args.trace),))
            report["trace"] = str(args.trace)
    report["completed"] = True
    save(args.output, report)
    print("FLAGOS_S5000_RESULT", json.dumps(report["median"]), flush=True)


if __name__ == "__main__":
    main()
