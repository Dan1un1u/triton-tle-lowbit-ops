"""Verify a saved paged tile through the public entry during real graph capture."""
import argparse
from contextlib import ExitStack
from inspect import signature
import os
from unittest.mock import patch

import torch

from lowbit_ops.families import family_kernels
from lowbit_ops.ops.attention import kernels, paged_tuning
from lowbit_ops.validation.attention_benchmark import (
    capture_graph, check_attention, fixed_prefill_rows, make_attention_inputs, make_paged_candidate, time_pair,
)


def verify_graph_profile(args, device, runtime):
    fp, quantized, _ = make_attention_inputs(
        args, torch.Generator().manual_seed(20261128), getattr(torch, args.tune_output_dtype),
    )

    def operation(settings, use_tuned_tile=False):
        call, _ = make_paged_candidate(settings, torch.Generator().manual_seed(20261129), fp,
                                       vendor_baseline=False, use_tuned_tile=use_tuned_tile)
        return call

    default = operation(args)
    default()
    runtime.synchronize()
    default_graph, default_output = capture_graph(runtime, default)

    configured = operation(args, use_tuned_tile=True)
    path = str(args.verify_tuning.resolve())
    with patch.dict(os.environ, FLAGOS_TLE_PAGED_TUNING=path):
        configured()
        runtime.synchronize()
        kernel = family_kernels(kernels.__package__, device)._attention
        with ExitStack() as probes:
            lookup = probes.enter_context(patch.object(paged_tuning, "tuned_tile", wraps=paged_tuning.tuned_tile))
            dispatch = probes.enter_context(patch.object(kernels, "_launch_attention", wraps=kernels._launch_attention))
            issued = probes.enter_context(patch.object(kernel, "run", wraps=kernel.run))
            graph, captured = capture_graph(runtime, configured)
    lookup.assert_called_once()
    dispatch.assert_called_once()
    profile_path, profile_device, workload = lookup.call_args.args
    selected = paged_tuning.tuned_tile(profile_path, profile_device, workload)
    if profile_path != path or selected is None:
        raise ValueError(f"No matching tile for {path} on {device}: {workload}")
    launch = dict(zip(paged_tuning._LAUNCH_FIELDS, selected))
    if any(dispatch.call_args.kwargs[key] != value for key, value in launch.items()):
        raise AssertionError("Captured launch differs from the selected profile entry")
    if not issued.called:
        raise AssertionError("The selected family Attention kernel did not launch during capture")
    launch_constants = []
    for call in issued.call_args_list:
        values = dict(zip(signature(kernel.fn).parameters, call.args)) | call.kwargs
        actual = {key: values[key] for key in ("BLOCK_Q", "BLOCK_K", "QUERY_HEAD_GROUP", "KEYS_PER_SPLIT",
                                              "num_stages", "num_warps")}
        if ((actual["BLOCK_Q"], actual["BLOCK_K"], actual["QUERY_HEAD_GROUP"], actual["num_stages"], actual["num_warps"])
                != (launch["block_queries"], launch["block_keys"], launch["query_head_group"],
                    launch["num_stages"], launch["num_warps"])):
            raise AssertionError(f"Unexpected Attention kernel constants: {actual}")
        launch_constants.append(actual)
    graph.replay()
    runtime.synchronize()
    settings = argparse.Namespace(**(vars(args) | launch))
    explicit = operation(settings)
    if not torch.equal(captured, explicit()):
        raise AssertionError("Graph replay differs from the explicit selected tile")
    checks = check_attention(settings, fp, quantized, None, captured,
                             fixed_pv_rows=fixed_prefill_rows(settings, configured.kernel_resources))
    if not checks["relative_l2_below_1_percent"]:
        raise AssertionError(checks)
    # Keep both captured output buffers live until all replays have finished.
    times = time_pair(runtime, default_graph.replay, graph.replay, args.warmup, args.repeats)
    return {
        "workload": workload, "target": paged_tuning._target(device), "captured_launch": launch,
        "default_graph_ms": times["fp16"], "profile_graph_ms": times["low_bit"],
        "kernel": kernel.fn.__module__ + "." + kernel.fn.__name__, "kernel_launches": launch_constants,
        "scope": "projected_qkv_with_cache_update" if args.include_kv_update else "prepared_inputs",
        "warmup": args.warmup, "repeats": args.repeats, "explicit_output_exact": True, "checks": checks,
    }
