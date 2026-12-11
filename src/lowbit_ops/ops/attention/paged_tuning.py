"""Select paged prefill launch parameters offline and reuse them in inference."""

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import warnings
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PROFILE_VERSION = 1
_LAUNCH_FIELDS = (
    "block_queries", "block_keys", "keys_per_split", "num_stages", "num_warps",
    "transpose_value_pages", "query_head_group",
)


def _source_fingerprint(source, device):
    from lowbit_ops.families import kernel_family

    digest = hashlib.sha256()
    files = [
        "ops/attention/kernels.py", f"ops/attention/{kernel_family(device)}.py", "ops/attention/tiles.py",
        "quantization/kernel_utils.py", "ops/attention/cache.py", "backends/ascend_910c/cache_ascend.py",
        "ops/attention/prefill_layout.py",
    ]
    if device.type == "musa":
        files.append("backends/mthreads_s5000/attention_tme.py")
    for filename in files:
        digest.update((source / filename).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


@cache
def _target(device):
    import torch
    import triton

    def installed(package):
        try:
            return version(package)
        except PackageNotFoundError:
            return None

    runtime = getattr(torch, device.type)
    return {
        "device": runtime.get_device_name(device),
        "target": str(triton.runtime.driver.active.get_current_target()),
        "torch": str(torch.__version__),
        "torch_npu": installed("torch-npu") if device.type == "npu" else None,
        "triton": triton.__version__,
        "flagtree": installed("flagtree"),
        "kernel_source": _source_fingerprint(Path(__file__).resolve().parents[2], device),
    }


def prefill_schedule(prefill_layout="default", prefill_accumulator="fused", prefill_value_tiled=False,
                     prefill_split_causal=False, prefill_pipeline=False, prefill_block_io=False,
                     prefill_full_prefix=False, prefill_row_major_value=False, prefill_affine_query=False, **_):
    if prefill_layout == "default":
        return None
    return {
        "layout": prefill_layout, "accumulator": prefill_accumulator, "value_tiled": prefill_value_tiled,
        "split_causal": prefill_split_causal, "pipeline": prefill_pipeline, "block_io": prefill_block_io,
        "full_prefix": prefill_full_prefix, "row_major_value": prefill_row_major_value,
        "affine_query": prefill_affine_query,
    }


def prefill_workload(shape, *, query_tokens, widths, page_size, bits, pv_int8, output_dtype,
                     reuse_value_sums, stage_active_kv, schedule=None):
    batch, heads, kv_heads, queries, keys, _ = shape
    workload = {
        "batch": batch, "heads": heads, "kv_heads": kv_heads, "queries": queries, "keys": keys,
        "query_tokens": query_tokens, "q_width": widths[0], "v_width": widths[1], "page_size": page_size,
        "bits": bits, "pv_int8": pv_int8, "output_dtype": str(output_dtype),
        "reuse_value_sums": reuse_value_sums, "stage_active_kv": stage_active_kv,
    }
    if schedule is not None:
        workload["prefill_schedule"] = schedule
    return workload


@cache
def _read_profile(path):
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if result.get("version") != PROFILE_VERSION:
        raise ValueError(f"unsupported paged attention tuning profile {path}")
    return result


@cache
def _matches_target(path, device):
    expected = _read_profile(path)["target"]
    actual = _target(device)
    if expected == actual:
        return True
    fields = sorted(key for key in expected.keys() | actual.keys()
                    if key not in expected or key not in actual or expected[key] != actual[key])
    warnings.warn(
        f"Paged Attention tuning profile {path} does not match the current target "
        f"({', '.join(fields)}). Using caller-provided launch parameters. "
        "Regenerate this profile with --autotune --graph on the target device.",
        RuntimeWarning, stacklevel=3,
    )
    return False


def tuned_tile(path, device, workload):
    if not _matches_target(path, device):
        return None
    for entry in _read_profile(path)["profiles"]:
        if entry["workload"] == workload and entry["selected"] is not None:
            launch = entry["selected"]["launch"]
            return tuple(launch[field] for field in _LAUNCH_FIELDS)
    return None


def _candidates(args, on_npu):
    # INT8 PV quantizes probabilities in BLOCK_K groups. Keep that group fixed.
    key_tiles = {args.block_keys}
    if args.fp16_pv:
        key_tiles.update(tile for tile in (64, 128) if args.page_size % tile == 0)
    query_tiles = {args.block_queries, 32, 64, 128} if on_npu else {args.block_queries, 64, 128, 256}
    choices = []

    def add(q, k, *, group=1, stages=1, split=None, transpose=False):
        if q % group or (split is not None and (split < k or split % k)):
            return
        launch = dict(block_queries=q, block_keys=k, num_stages=stages, keys_per_split=split,
                      num_warps=8 if args.prefill_layout == "default" and not on_npu and q == 256 else args.num_warps,
                      query_head_group=group, transpose_value_pages=transpose)
        if launch not in choices:
            choices.append(launch)

    add(args.block_queries, args.block_keys, group=args.query_head_group, stages=args.num_stages or 1,
        split=args.keys_per_split, transpose=args.transpose_value_pages)
    if args.prefill_layout != "default":
        query_tiles = (64, 128) if on_npu else (32, 64) if args.device.startswith("musa") else (256, 512)
        key_tiles = (128, 256) if on_npu else (64, 128)
        for q in query_tiles:
            if args.prefill_full_prefix and args.queries * args.query_head_group % q:
                continue
            for k in key_tiles:
                add(q, k, group=args.query_head_group, stages=args.num_stages or 1, split=args.keys_per_split)
        return choices
    if args.device.startswith("musa") and args.fp16_pv and not args.transpose_value_pages:
        # Extending the key tile shortens the online Softmax loop. Test this
        # separately from sharing K/V reads and changing the pipeline depth.
        q, k = args.block_queries, args.block_keys
        stages = args.num_stages or 1
        add(q, 128, group=args.query_head_group, stages=stages, split=args.keys_per_split)
        for group in (2, 4, 8):
            if (args.heads // args.kv_heads) % group == 0:
                add(q, k, group=group, stages=stages, split=args.keys_per_split)
        for depth in (1, 3):
            add(q, k, group=args.query_head_group, stages=depth, split=args.keys_per_split)
        return choices
    for k in sorted(key_tiles):
        transpose = not on_npu and args.bits == 8 and args.fp16_pv and not args.stage_active_kv
        transpose = transpose and args.page_size % k == 0 and args.dim >= 32 and (args.dim & (args.dim - 1)) == 0
        for q in sorted(query_tiles):
            if q <= max(32, args.queries):
                add(q, k, transpose=transpose)
        if on_npu:
            add(64, k, stages=2)
            if args.keys > 8192:
                add(64, k, split=8192)
        elif transpose:
            group = args.heads // args.kv_heads
            if 1 < group <= 8 and args.queries >= 32:
                add(256, k, group=group, transpose=True)
                if args.keys > 8192:
                    add(256, k, group=group, split=8192, transpose=True)
    return choices


def _measure_graph(runtime, graph, warmup, repeats):
    for _ in range(warmup):
        graph.replay()
    runtime.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = runtime.Event(enable_timing=True), runtime.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def _tune_shape(args, device, runtime):
    import torch

    from lowbit_ops.validation.attention_benchmark import capture_graph, check_attention, fixed_prefill_rows, make_attention_inputs, make_paged_candidate

    output_dtype = getattr(torch, args.tune_output_dtype)
    fp, quantized, _ = make_attention_inputs(args, torch.Generator().manual_seed(20261128), output_dtype)
    workload = prefill_workload(
        (args.batch, args.heads, args.kv_heads, args.queries, args.keys, 0),
        query_tokens=args.batch * args.queries, widths=(args.dim, args.dim), page_size=args.page_size,
        bits=args.bits, pv_int8=not args.fp16_pv, output_dtype=output_dtype,
        reuse_value_sums=args.reuse_value_sums, stage_active_kv=args.stage_active_kv,
        schedule=prefill_schedule(**vars(args)),
    )

    def candidate_for(launch, full):
        settings = argparse.Namespace(**(vars(args) | launch | {"full_reference": full}))
        candidate, _ = make_paged_candidate(settings, torch.Generator().manual_seed(20261129), fp,
                                            vendor_baseline=False)
        output = candidate()
        fixed = fixed_prefill_rows(settings, candidate.kernel_resources)
        checks = check_attention(settings, fp, quantized, None, output, fixed_pv_rows=fixed)
        return candidate, output, checks

    candidates = []
    for launch in _candidates(args, device.type == "npu"):
        print(json.dumps({"keys": args.keys, "trial": launch}), file=sys.stderr, flush=True)
        record = {"launch": launch}
        try:
            candidate, output, checks = candidate_for(launch, False)
            if not checks["relative_l2_below_1_percent"]:
                record["rejected"] = "PyTorch reference check"
            else:
                verified = output.clone()
                runtime.synchronize()
                graph, replayed = capture_graph(runtime, candidate)
                graph.replay()
                runtime.synchronize()
                if not torch.equal(verified, replayed):
                    record["rejected"] = "graph output changed"
                else:
                    record.update(median_ms=_measure_graph(runtime, graph, args.warmup, args.repeats),
                                  relative_l2=checks["low_bit_relative_l2"])
                del graph, replayed, verified
        except Exception as error:
            if type(error).__name__ not in ("CompilationError", "MLIRCompilationError", "OutOfResources", "PTXASError"):
                raise
            lines = str(error).splitlines()
            reason = next((line.strip() for line in lines if "ub overflow" in line), str(error).strip())
            record["rejected"] = f"{type(error).__name__}: {reason[:420]}"
        candidates.append(record)
        print(json.dumps(record), file=sys.stderr, flush=True)

    selected = None
    ranked = sorted((row for row in candidates if "median_ms" in row), key=lambda row: row["median_ms"])
    for record in ranked:
        _, _, checks = candidate_for(record["launch"], True)
        if checks["relative_l2_below_1_percent"]:
            selected = record | {"full_relative_l2": checks["low_bit_full_relative_l2"]}
            break
        record["rejected"] = "full PyTorch reference check"
    return {"workload": workload, "selected": selected, "candidates": candidates}


def tune_graphs(args, device, runtime):
    report = {
        "version": PROFILE_VERSION, "target": _target(device), "timing": "device_graph",
        "scope": "projected_qkv_with_cache_update" if args.include_kv_update else "prepared_inputs",
        "profiles": [],
    }

    def write():
        if args.output:
            with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, encoding="utf-8",
                                             suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(report, handle, indent=2)
                handle.write("\n")
            temporary.replace(args.output)

    for keys in dict.fromkeys(args.tune_contexts or (args.keys,)):
        settings = argparse.Namespace(**(vars(args) | {"keys": keys}))
        report["profiles"].append(_tune_shape(settings, device, runtime))
        write()
    print(json.dumps(report, indent=2))
    return all(entry["selected"] is not None for entry in report["profiles"])
