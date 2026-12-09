"""One-device graph benchmark using the stock Hygon DAS vLLM image."""
import argparse
from collections import Counter
import hashlib
import json
import os
import random
import statistics
import struct
import time
from pathlib import Path

INPUT_TOKENS = 32768
OUTPUT_TOKENS = 128
CHUNK = 8192
INPUT_HASH = "e73d5c2e0b7ef8ce5af3ddeaae40903b87e330b164ff029cfe2c35493d909432"
OUTPUT_HASH = "cf938f7a6e21ea9b54173c7f8e14f031d94f983f5c931e7dd4364ec466bc045e"
METRICS = ("prefill_s", "decode_s", "wall_s", "ttft_s", "tpot_ms")


def token_hash(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def load_workload(path):
    rng = random.Random(20261129)
    prompt = [rng.randrange(1024, 16384) for _ in range(INPUT_TOKENS)]
    trajectory = json.loads(path.read_text(encoding="utf-8"))
    output = trajectory["tokens"]
    if token_hash(prompt) != INPUT_HASH or trajectory["input_sha256"] != INPUT_HASH:
        raise ValueError("Prompt differs from the archived benchmark")
    if len(output) != OUTPUT_TOKENS or token_hash(output) != OUTPUT_HASH:
        raise ValueError("Decode trajectory differs from the archived benchmark")
    return prompt, output


_AITER_TRACE = {"calls": 0, "capture_calls": 0, "asm_calls": 0, "asm_capture_calls": 0}
_AITER_RESTORE = []
_ASM_SHAPE_SOLUTIONS = Counter()
_ASM_GRAPH_SOLUTIONS = Counter()


def trace_aiter_calls():
    from functools import wraps
    import importlib
    import torch

    def wrap(original, asm):
        @wraps(original)
        def traced_fused_moe(*args, **kwargs):
            _AITER_TRACE["calls"] += 1
            key = None
            if asm:
                _AITER_TRACE["asm_calls"] += 1
                hidden = args[0] if args else kwargs["hidden_states"]
                key = f"{hidden.shape[0]}:{kwargs.get('solution_id')}"
                _ASM_SHAPE_SOLUTIONS[key] += 1
            if torch.cuda.is_current_stream_capturing():
                _AITER_TRACE["capture_calls"] += 1
                if asm:
                    _AITER_TRACE["asm_capture_calls"] += 1
                    _ASM_GRAPH_SOLUTIONS[key] += 1
            return original(*args, **kwargs)

        return traced_fused_moe

    for module_name, name, asm in (
        ("aiter.fused_moe", "fused_moe", False),
        ("aiter.fused_moe_asm_wna16", "fused_experts_asm_impl", True),
    ):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
            continue
        original = getattr(module, name)
        setattr(module, name, wrap(original, asm))
        _AITER_RESTORE.append((module, name, original))


if __name__ == "bw1000_official_aiter_graph":
    import os

    if os.environ.get("BW1000_AUDIT_AITER") == "1":
        trace_aiter_calls()


class AuditWorker:
    def aiter_audit_counts(self):
        return dict(_AITER_TRACE, shape_solutions=dict(_ASM_SHAPE_SOLUTIONS),
                    graph_solutions=dict(_ASM_GRAPH_SOLUTIONS))

    def release_aiter_audit(self):
        for module, name, original in _AITER_RESTORE:
            setattr(module, name, original)
        _AITER_RESTORE.clear()
        return dict(_AITER_TRACE, shape_solutions=dict(_ASM_SHAPE_SOLUTIONS),
                    graph_solutions=dict(_ASM_GRAPH_SOLUTIONS))

    def install_native_audit(self, tokens):
        import torch

        runner = self.model_runner
        original_sample = runner._sample
        original_execute = runner.execute_model
        self._bw1000_active = False
        self._bw1000_replays = 0
        self._bw1000_scheduled = []
        self._bw1000_index = 0
        fixed = {dtype: torch.tensor(tokens, dtype=dtype, device=runner.device)
                 for dtype in (torch.int32, torch.int64)}
        graph_type = torch.cuda.CUDAGraph
        original_replay = graph_type.replay

        def replay(graph, *args, **kwargs):
            result = original_replay(graph, *args, **kwargs)
            if self._bw1000_active:
                self._bw1000_replays += 1
            return result

        def execute(scheduler_output, *args, **kwargs):
            if self._bw1000_active:
                scheduled = getattr(scheduler_output, "total_num_scheduled_tokens", None)
                if scheduled is not None:
                    self._bw1000_scheduled.append(int(scheduled))
            return original_execute(scheduler_output, *args, **kwargs)

        def sample(logits, spec_decode_metadata=None):
            result = original_sample(logits, spec_decode_metadata)
            if result is None or not self._bw1000_active:
                return result
            discard = getattr(runner, "discard_request_mask", None)
            cpu_mask = getattr(discard, "np", None)
            if ((cpu_mask is not None and cpu_mask[0])
                    or sum(self._bw1000_scheduled) < INPUT_TOKENS):
                return result
            sampled = result.sampled_token_ids
            if (spec_decode_metadata is not None or sampled.numel() != 1
                    or self._bw1000_index >= OUTPUT_TOKENS):
                raise RuntimeError(f"Unexpected sampler result at step {self._bw1000_index}")
            result.sampled_token_ids = fixed[sampled.dtype][self._bw1000_index:self._bw1000_index + 1].view_as(sampled)
            self._bw1000_index += 1
            return result

        graph_type.replay = replay
        runner.execute_model = execute
        runner._sample = sample

        methods, attention, schemes = Counter(), Counter(), Counter()
        probes = {}
        targets = {"dense_probe": ".layers.0.self_attn.qkv_proj",
                   "moe_probe": ".layers.0.mlp.experts"}
        for name, layer in runner.model.named_modules():
            method = getattr(layer, "quant_method", None)
            if method is not None:
                methods[type(method).__name__] += 1
            impl = getattr(layer, "impl", None)
            if impl is not None and hasattr(layer, "kv_cache"):
                attention[type(impl).__module__ + "." + type(impl).__name__] += 1
            scheme = getattr(layer, "scheme", None)
            if scheme is not None:
                schemes[type(scheme).__name__] += 1
            for key, suffix in targets.items():
                if name.endswith(suffix):
                    probes[key] = dict(name=name, method=type(method).__name__,
                                       scheme=type(scheme).__name__,
                                       method_module=type(method).__module__,
                                       kernel=type(getattr(scheme, "kernel", None)).__name__,
                                       parameters={k: str(p.dtype) for k,p in layer.named_parameters(recurse=False)})
        properties = torch.cuda.get_device_properties(runner.device)
        return dict(rank=self.rank, device=properties.name, pci_bus_id=properties.pci_bus_id,
                    visible_devices=torch.cuda.device_count(), quant_methods=dict(methods), attention_impls=dict(attention),
                    schemes=dict(schemes), graph_type=graph_type.__module__+"."+graph_type.__name__, **probes)

    def begin_native_request(self):
        self._bw1000_active = True
        self._bw1000_index = 0
        self._bw1000_replays = 0
        self._bw1000_scheduled = []
        return self.rank

    def finish_native_request(self):
        self._bw1000_active = False
        return dict(rank=self.rank, frozen_output_steps=self._bw1000_index,
                    graph_replays=self._bw1000_replays, scheduled_items=self._bw1000_scheduled)


def publish(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def metric_time(metrics, *names):
    for name in names:
        value = getattr(metrics, name, None)
        if value is not None:
            return value
    raise RuntimeError(f"No request metric {names} in {metrics}")


def sample_request(engine, prompt, sampler, index):
    if engine.collective_rpc("begin_native_request", timeout=60) != [0]:
        raise RuntimeError("Expected one worker at rank zero")
    started = time.perf_counter()
    (request,) = engine.generate([{"prompt_token_ids": prompt}], sampler, use_tqdm=False)
    elapsed = time.perf_counter() - started
    (audit,) = engine.collective_rpc("finish_native_request", timeout=60)
    response = request.outputs[0].token_ids
    if len(response) != OUTPUT_TOKENS or token_hash(response) != OUTPUT_HASH:
        raise RuntimeError(f"Output trajectory mismatch: {len(response)}, {token_hash(response)}, {audit}")
    if audit["graph_replays"] != OUTPUT_TOKENS - 1 or audit["frozen_output_steps"] != OUTPUT_TOKENS:
        raise RuntimeError(f"Expected {OUTPUT_TOKENS-1} decode graph replays: {audit}")
    if [n for n in audit["scheduled_items"] if n > 1] != [CHUNK] * (INPUT_TOKENS // CHUNK):
        raise RuntimeError(f"Expected four {CHUNK}-token prefill chunks: {audit}")
    metrics = request.metrics
    if metrics is None or getattr(metrics, "is_corrupted", False):
        raise RuntimeError(f"Unexpected scheduler timing: {metrics}")
    scheduled = metric_time(metrics, "scheduled_ts", "first_scheduled_time")
    first = metric_time(metrics, "first_token_ts", "first_token_time")
    last = metric_time(metrics, "last_token_ts", "last_token_time")
    prefill = first - scheduled
    decode = last - first
    ttft = getattr(metrics, "first_token_latency", None)
    if ttft is None:
        ttft = first - metric_time(metrics, "arrival_time", "arrival_ts")
    if min(prefill, decode, elapsed, ttft) <= 0:
        raise RuntimeError(f"Nonpositive request timing: {metrics}")
    return dict(round=index, prefill_s=prefill, decode_s=decode, wall_s=elapsed,
                ttft_s=ttft, tpot_ms=1000*decode/(OUTPUT_TOKENS-1),
                output_token_sha256=token_hash(response), audit=audit)


def main():
    from vllm import LLM, SamplingParams, __version__

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--arm", choices=("bf16", "w8a8"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    prompt, output = load_workload(args.trajectory)
    metadata = json.loads((args.model/"config.json").read_text(encoding="utf-8"))
    quant = (metadata.get("quantization_config") or {}).get("quant_method")
    if quant != (None if args.arm == "bf16" else "compressed-tensors"):
        raise RuntimeError(f"Unexpected model metadata for {args.arm}: {quant}")
    options = dict(model=str(args.model), tokenizer=str(args.tokenizer), dtype="bfloat16",
                   tensor_parallel_size=1, enforce_eager=False, trust_remote_code=False,
                   max_model_len=INPUT_TOKENS + OUTPUT_TOKENS, max_num_batched_tokens=CHUNK,
                   max_num_seqs=1, enable_chunked_prefill=True, enable_prefix_caching=False,
                   gpu_memory_utilization=0.99, kv_cache_dtype="auto",
                   kv_cache_memory_bytes=33280 * 48 * 4 * 128 * 2 * 2,
                   disable_log_stats=False,
                   async_scheduling=False, compilation_config={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",
                                                                 "cudagraph_capture_sizes":[1]},
                   worker_extension_cls="bw1000_official_aiter_graph.AuditWorker")
    if quant:
        options["quantization"] = "slimquant_marlin"
    else:
        options["moe_backend"] = "aiter"
    report = dict(arm=args.arm, completed=False, vllm=__version__, options=options,
                  input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS,
                  input_sha256=INPUT_HASH, output_sha256=OUTPUT_HASH, warmup=[], samples=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish(args.output, report)
    print("BW1000_ENGINE_START", json.dumps(options), flush=True)
    engine = LLM(**options)
    config = engine.llm_engine.vllm_config
    mode = config.compilation_config.cudagraph_mode.name
    if mode != "FULL_DECODE_ONLY":
        raise RuntimeError(f"Effective graph mode is {mode}")
    report["effective_graph_mode"] = mode
    report["effective_cache"] = dict(dtype=config.cache_config.cache_dtype,
                                     block_size=config.cache_config.block_size,
                                     num_gpu_blocks=config.cache_config.num_gpu_blocks)
    report["effective_scheduler"] = dict(max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
                                          async_scheduling=config.scheduler_config.async_scheduling)
    (native,) = engine.collective_rpc("install_native_audit", timeout=90, args=(output,))
    report["native_dispatch"] = native
    publish(args.output, report)
    print("BW1000_NATIVE_DISPATCH", json.dumps(native), flush=True)
    if native["visible_devices"] != 1 or native["pci_bus_id"] != int(os.environ.get("BW1000_EXPECTED_PCI_BUS", "245")):
        raise RuntimeError(f"Unexpected HCU selection: {native}")
    probes = [native[key] for key in ("moe_probe", "dense_probe")]
    if args.arm == "w8a8":
        integer_weights = {"torch.int8", "torch.uint8", "torch.int32"}
        if not all(any(dtype in integer_weights and "weight" in name and "scale" not in name
                       for name, dtype in probe["parameters"].items()) for probe in probes):
            raise RuntimeError(f"INT8 weights missing from the runtime dispatch: {native}")
        symbols = " ".join([*native["quant_methods"], *native["schemes"]]).lower()
        if ("w8a8" not in symbols or "int8" not in symbols
                or "MarlinMoEMethod" not in native["moe_probe"]["method"]):
            raise RuntimeError(f"W8A8 scheme not selected: {native}")
    elif not all("torch.bfloat16" in probe["parameters"].values() for probe in probes):
        raise RuntimeError(f"BF16 weights missing from the runtime dispatch: {native}")
    if args.arm == "bf16":
        (trace_before,) = engine.collective_rpc("aiter_audit_counts", timeout=60)
        shape_config = json.loads(Path("/work/native-shape-results.json").read_text())
        assert shape_config["complete"] and shape_config.get("decode_graph_winner")
        solutions = {row["token"]: row["sol_id"] for row in shape_config["added_rows"]}
        decode_key = f"1:{solutions[1]}"
        if trace_before["graph_solutions"].get(decode_key, 0) < 48:
            raise RuntimeError(f"Expected AITER MoE in decode graph capture: {trace_before}")
        report["aiter_calls_before_first_request"] = trace_before
        publish(args.output, report)
    sampler = SamplingParams(temperature=0.0, max_tokens=OUTPUT_TOKENS,
                             min_tokens=OUTPUT_TOKENS, ignore_eos=True)
    for group, count in (("warmup", args.warmup), ("samples", args.repeats)):
        for index in range(count):
            row = sample_request(engine, prompt, sampler, index)
            if args.arm == "bf16" and group == "warmup" and index == 0:
                (trace_after,) = engine.collective_rpc("release_aiter_audit", timeout=60)
                prefill_key = f"8192:{solutions[8192]}"
                prefill_calls = (trace_after["shape_solutions"].get(prefill_key, 0)
                                 - trace_before["shape_solutions"].get(prefill_key, 0))
                if prefill_calls < 4 * 48:
                    raise RuntimeError(f"Expected AITER MoE calls during real prefill: {trace_before}, {trace_after}")
                report["aiter_capture_calls"] = trace_before["graph_solutions"][decode_key]
                report["aiter_asm_capture_calls"] = trace_before["asm_capture_calls"]
                report["aiter_asm_prefill_calls"] = trace_after["asm_calls"] - trace_before["asm_calls"]
                report["aiter_prefill_calls"] = prefill_calls
                report["aiter_solution_by_tokens"] = solutions
                print("BW1000_AITER_VERIFIED", report["aiter_capture_calls"], prefill_calls,
                      json.dumps(solutions), flush=True)
            report[group].append(row)
            print("BW1000_REQUEST", group, json.dumps(row), flush=True)
            publish(args.output, report)
    report["median"] = {key: statistics.median(row[key] for row in report["samples"]) for key in METRICS}
    report["completed"] = True
    publish(args.output, report)
    print("BW1000_RESULT", args.arm, json.dumps(report["median"]), flush=True)


if __name__ == "__main__":
    main()
