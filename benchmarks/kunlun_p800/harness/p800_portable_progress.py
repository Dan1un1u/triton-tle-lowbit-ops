"""One-device graph benchmark using the stock Kunlun xvLLM image."""
import argparse
from collections import Counter
import hashlib
import os
import json
import random
import statistics
import struct
import time
from pathlib import Path

INPUT_TOKENS = 32768
OUTPUT_TOKENS = 128
CHUNK = 8192
PAGE = 128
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


class AuditWorker:
    def install_native_audit(self, tokens):
        import torch

        runner = self.model_runner
        original_sample = runner._sample
        original_execute = runner.execute_model
        self._p800_active = False
        self._p800_replays = 0
        self._p800_scheduled = []
        self._p800_index = 0
        fixed = {dtype: torch.tensor(tokens, dtype=dtype, device=runner.device)
                 for dtype in (torch.int32, torch.int64)}
        graph_type = torch.cuda.CUDAGraph
        original_replay = graph_type.replay

        def replay(graph, *args, **kwargs):
            result = original_replay(graph, *args, **kwargs)
            if self._p800_active:
                self._p800_replays += 1
            return result

        def execute(scheduler_output, *args, **kwargs):
            if self._p800_active:
                scheduled = getattr(scheduler_output, "total_num_scheduled_tokens", None)
                if scheduled is not None:
                    self._p800_scheduled.append(int(scheduled))
            return original_execute(scheduler_output, *args, **kwargs)

        def sample(logits, spec_decode_metadata=None):
            result = original_sample(logits, spec_decode_metadata)
            if result is None or not self._p800_active:
                return result
            discard = getattr(runner, "discard_request_mask", None)
            cpu_mask = getattr(discard, "np", None)
            if cpu_mask is not None and cpu_mask[0]:
                return result
            sampled = result.sampled_token_ids
            if (spec_decode_metadata is not None or sampled.numel() != 1
                    or self._p800_index >= OUTPUT_TOKENS):
                raise RuntimeError(f"Unexpected sampler result at step {self._p800_index}")
            result.sampled_token_ids = fixed[sampled.dtype][self._p800_index:self._p800_index + 1].view_as(sampled)
            self._p800_index += 1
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
                                       parameters={k: str(p.dtype) for k,p in layer.named_parameters(recurse=False)})
        return dict(rank=self.rank, quant_methods=dict(methods), attention_impls=dict(attention),
                    schemes=dict(schemes), graph_type=graph_type.__module__+"."+graph_type.__name__, **probes)

    def begin_native_request(self):
        self._p800_active = True
        self._p800_index = 0
        self._p800_replays = 0
        self._p800_scheduled = []
        return self.rank

    def finish_native_request(self):
        self._p800_active = False
        return dict(rank=self.rank, frozen_output_steps=self._p800_index,
                    graph_replays=self._p800_replays, scheduled_items=self._p800_scheduled)


def publish(path, data):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def sample_request(engine, prompt, sampler, index):
    if engine.collective_rpc("begin_native_request", timeout=60) != [0]:
        raise RuntimeError("Expected one worker at rank zero")
    started = time.perf_counter()
    (request,) = engine.generate([{"prompt_token_ids": prompt}], sampler, use_tqdm=False)
    elapsed = time.perf_counter() - started
    (audit,) = engine.collective_rpc("finish_native_request", timeout=60)
    response = request.outputs[0].token_ids
    natural = bool(getattr(engine, '_p800_natural_sampling', False))
    assert audit.get('natural_sampling', False) == natural, audit
    if len(response) != OUTPUT_TOKENS or (not natural and token_hash(response) != OUTPUT_HASH):
        raise RuntimeError(f"Output trajectory mismatch: {len(response)}, {token_hash(response)}, {audit}")
    if audit["graph_replays"] != OUTPUT_TOKENS - 1 or audit["frozen_output_steps"] != OUTPUT_TOKENS:
        raise RuntimeError(f"Expected {OUTPUT_TOKENS-1} decode graph replays: {audit}")
    if [n for n in audit["scheduled_items"] if n > 1] != [CHUNK] * (INPUT_TOKENS // CHUNK):
        raise RuntimeError(f"Expected four {CHUNK}-token prefill chunks: {audit}")
    metrics = request.metrics
    if metrics is None or getattr(metrics, "is_corrupted", False) or metrics.scheduled_ts <= 0:
        raise RuntimeError(f"Unexpected scheduler timing: {metrics}")
    prefill = metrics.first_token_ts - metrics.scheduled_ts
    decode = metrics.last_token_ts - metrics.first_token_ts
    if min(prefill, decode, elapsed, metrics.first_token_latency) <= 0:
        raise RuntimeError(f"Nonpositive request timing: {metrics}")
    return dict(round=index, prefill_s=prefill, decode_s=decode, wall_s=elapsed,
                ttft_s=metrics.first_token_latency, tpot_ms=1000*decode/(OUTPUT_TOKENS-1),
                output_token_sha256=token_hash(response), audit=audit,
                natural_token_ids=list(response) if natural else None)


def main():
    from vllm import LLM, SamplingParams, __version__

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--arm", choices=("bf16", "w8a8", "portable"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", type=Path)
    args = parser.parse_args()
    prompt, output = load_workload(args.trajectory)
    metadata = json.loads((args.model/"config.json").read_text(encoding="utf-8"))
    quant = (metadata.get("quantization_config") or {}).get("quant_method")
    if quant != (None if args.arm == "bf16" else "compressed-tensors"):
        raise RuntimeError(f"Unexpected model metadata for {args.arm}: {quant}")
    options = dict(model=str(args.model), tokenizer=str(args.tokenizer), dtype="bfloat16",
                   tensor_parallel_size=1, enforce_eager=False, trust_remote_code=False,
                   max_model_len=INPUT_TOKENS + OUTPUT_TOKENS, max_num_batched_tokens=CHUNK,
                   max_num_seqs=1, block_size=PAGE, enable_chunked_prefill=True, enable_prefix_caching=False,
                   gpu_memory_utilization=0.88, num_gpu_blocks_override=260, disable_log_stats=False,
                   async_scheduling=False, compilation_config={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY",
                                                                 "cudagraph_capture_sizes":[1]},
                   worker_extension_cls="portable_timeline_worker.PortableTimelineWorker")
    if quant:
        options["quantization"] = quant
    if args.arm == "portable":
        options["worker_cls"] = "p800_chunk_profile_worker.PackedDecodeWorker"
    report = dict(arm=args.arm, completed=False, vllm=__version__, options=options,
                  input_tokens=INPUT_TOKENS, output_tokens=OUTPUT_TOKENS,
                  input_sha256=INPUT_HASH, output_sha256=OUTPUT_HASH, warmup=[], samples=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish(args.output, report)
    print("P800_ENGINE_START", json.dumps(options), flush=True)
    engine = LLM(**options)
    config = engine.llm_engine.vllm_config
    mode = config.compilation_config.cudagraph_mode.name
    if mode != "FULL_DECODE_ONLY":
        raise RuntimeError(f"Effective graph mode is {mode}")
    report["effective_graph_mode"] = mode
    report["effective_scheduler"] = dict(max_num_batched_tokens=config.scheduler_config.max_num_batched_tokens,
                                          async_scheduling=config.scheduler_config.async_scheduling)
    (native,) = engine.collective_rpc("install_native_audit", timeout=90, args=(output,))
    assert engine.collective_rpc("install_timeline", timeout=90, args=("portable",)) == [0]
    report["native_dispatch"] = native
    publish(args.output, report)
    print("P800_NATIVE_DISPATCH", json.dumps(native), flush=True)
    if args.arm in ("w8a8", "portable"):
        if not (any("W8A8Int8" in k and "Kunlun" in k for k in native["quant_methods"])
                and "torch.int8" in native["moe_probe"]["parameters"].values()
                and "torch.int8" in native["dense_probe"]["parameters"].values()):
            raise RuntimeError(f"Vendor W8A8 dispatch did not pass the audit: {native}")
    sampler = SamplingParams(temperature=0.0, max_tokens=OUTPUT_TOKENS,
                             min_tokens=OUTPUT_TOKENS, ignore_eos=True)
    assert engine.collective_rpc("set_p800_page_pack", timeout=60, args=(True,)) == [0]
    report["decode_vector"] = os.environ.get("FLAGOS_P800_DECODE_VECTOR_OPERAND") == "1"
    (capture,) = engine.collective_rpc("p800_captured_qkv_writes", timeout=60)
    assert capture["packed"] >= 48 and capture["packed"] % 48 == 0 and capture["stock"] == 0, capture
    report["captured_qkv_writes"] = capture
    (layout_counts,) = engine.collective_rpc("p800_decode_layout_counts", timeout=60)
    report["decode_layout_counts"] = layout_counts
    native = os.environ.get("FLAGOS_P800_NATIVE_DECODE_QK") == "1"
    resident = os.environ.get("FLAGOS_P800_RESIDENT_DECODE_SCALES") == "1"
    assert layout_counts["native_qk" if native else "expanded_qk"] >= 48, layout_counts
    assert layout_counts["expanded_qk" if native else "native_qk"] == 0, layout_counts
    assert layout_counts["resident_scales" if resident else "transpose_scales"] >= 48, layout_counts
    assert layout_counts["transpose_scales" if resident else "resident_scales"] == 0, layout_counts
    for group, rounds in (("warmup", args.warmup), ("samples", args.repeats)):
        for index in range(2*rounds):
            arm = "candidate" if (index + index//2) % 2 else "control"
            assert engine.collective_rpc("set_merge_compare_arm", timeout=60, args=(arm,)) == [0]
            for method, value in (
                ("set_raw_prefill_mode", "both"),
                ("set_p800_query_fold", False),
                ("set_p800_head_norm", True),
                ("set_p800_moe_combine", True),
                ("set_p800_row_repair", True),
            ):
                assert engine.collective_rpc(method, timeout=60, args=(value,)) == [0]
            selected = {24576,32768}
            if arm == "candidate":
                selected.update(int(x) for x in os.environ["P800_SHORT_CONTEXTS"].split(","))
            expected_fast=48*len(selected)
            assert engine.collective_rpc("prepare_timeline", timeout=60,args=(False,)) == [0]
            row = sample_request(engine, prompt, sampler, index)
            (events,) = engine.collective_rpc("read_timeline", timeout=60)
            row["phase_event_ms"] = events[:4]+[["D",127,sum(e[2] for e in events[4:])]]
            row.update(compare_arm=arm)
            prefill = row["audit"]["portable_prefill_dispatch"]
            calls = prefill.get("prefill_output_merge_candidate",0)
            assert calls == 192, (arm, calls)
            history_calls = prefill.get("prefill_history_fringe384", 0)
            active_contexts = (8192, 16384, 24576, 32768)
            assert history_calls == 48 * len(active_contexts), (arm, prefill)
            assert prefill.get("prefill_history_early_value", 0) == 192, (arm, prefill)
            assert prefill.get("prefill_batched_windows", 0) == 192, (arm, prefill)
            assert prefill.get("prefill_sdnn_history_ring", 0) == 192, (arm, prefill)
            assert prefill.get("prefill_sampled_anchor", 0) == expected_fast, (arm, prefill)
            assert prefill.get("prefill_sampled_bound", 0) == expected_fast, (arm, prefill)
            assert prefill.get("prefill_sampled_split_pack", 0) == expected_fast, (arm, prefill)
            assert prefill.get("prefill_vector_scale", 0) == expected_fast, (arm, prefill)
            assert prefill.get("prefill_range_cohort", 0) == expected_fast, (arm, prefill)
            assert prefill.get("prefill_grouped_cohort", 0) == expected_fast, (arm, prefill)
            assert prefill.get("prefill_cohort_key384", 0) == expected_fast, (arm, prefill)
            assert prefill.get("prefill_key384_tile_bound", 0) == expected_fast, (arm, prefill)
            for length in (8192, 16384, 24576, 32768):
                assert prefill.get(f"prefill_sdnn_history_context_{length}", 0) == 48, (arm, length, prefill)
                expected = 48 if length in selected else 0
                assert prefill.get(f"prefill_sampled_anchor_{length}", 0) == expected, (arm, length, prefill)
            for context in (8192, 16384, 24576, 32768):
                expected = 48 if context in active_contexts else 0
                assert prefill.get(f"prefill_fringe384_context_{context}", 0) == expected, (context, arm, prefill)
            row["output_merge_dispatch"] = calls
            row["fringe_history_dispatch"] = history_calls
            assert prefill["prefill_native_int8_qk"] == 192, prefill
            assert prefill["prefill_query_word_pack"] == 192, prefill
            assert prefill["prefill_kv_word_pack"] == 192, prefill
            assert prefill["prefill_direct_merge"] == 192, prefill
            assert prefill["prefill_wide_history"] == 192, prefill
            assert prefill["prefill_history_span_2048"] == 48, prefill
            assert prefill["prefill_history_span_4096"] == 96, prefill
            assert prefill["prefill_history_span_16384"] == 48, prefill
            assert prefill["packed_moe_async"] == 192, prefill
            assert prefill["prefill_folded_visible"] == 144, prefill
            assert prefill.get("prefill_query_raw", 0) == 0, prefill
            if group == "warmup" and index == 0:
                dispatch = report["native_dispatch"]["portable_decode_capture"]
                fast_norm = os.environ.get("FLAGOS_P800_DECODE_HEAD_NORM") == "1"
                if fast_norm:
                    assert dispatch.get("decode_head_rmsnorm_raw",0) == dispatch["rmsnorm_heads"] >= 96, dispatch
                else:
                    assert not dispatch.get("decode_head_rmsnorm_raw",0), dispatch
            assert row["audit"]["graph_replays"] == 127
            assert row["audit"]["scheduled_items"][:4] == [8192] * 4
            row["prefill_attention_dispatch"] = prefill
            report[group].append(row)
            publish(args.output, report)
            print("P800_MERGE_PAIRED", group, index, arm, row["prefill_s"], row["decode_s"], row["wall_s"], flush=True)
    if args.profile:
        args.profile.parent.mkdir(parents=True, exist_ok=True)
        print("P800_PROFILE_START", args.arm, flush=True)
        assert engine.collective_rpc("start_native_profile", timeout=90, args=(str(args.profile),)) == [0]
        try:
            report["profiled_request"] = sample_request(engine, prompt, sampler, 0)
        finally:
            assert engine.collective_rpc("stop_native_profile", timeout=240) == [0]
        print("P800_PROFILE_DONE", args.arm, flush=True)
    pairs=[]
    for i in range(0,len(report["samples"]),2):
        grouped={r["compare_arm"]:r for r in report["samples"][i:i+2]}
        assert set(grouped)=={"control","candidate"}
        pairs.append({k:1000*(grouped["control"][k]-grouped["candidate"][k]) for k in METRICS})
    report["median"]={arm:{k:statistics.median(r[k] for r in report["samples"] if r["compare_arm"]==arm)
                            for k in METRICS}
                      for arm in ("control","candidate")}
    report["paired_savings_ms"]=pairs
    report["median_pair_savings_ms"]={k:statistics.median(x[k] for x in pairs) for k in METRICS}
    report["completed"] = True
    publish(args.output, report)
    print("P800_RESULT", args.arm, json.dumps(report["median"]), flush=True)


if __name__ == "__main__":
    main()

