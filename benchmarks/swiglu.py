"""Graph-replay equivalence check and wall timings for the SwiGLU pilot."""

import argparse
import importlib
import importlib.util
import json
import math
import statistics
import sys
import time

import torch

from lowbit_ops.dispatch import select_swiglu
from lowbit_ops.ops.swiglu import swiglu_int8
from lowbit_ops.ops.swiglu.reference import swiglu_int8_reference


def load_previous(path):
    spec = importlib.util.spec_from_file_location("frozen_swiglu", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.swiglu_int8


def capture(runtime, device_type, call):
    graph_type = {"npu": "NPUGraph", "cuda": "CUDAGraph", "musa": "MUSAGraph"}[device_type]
    graph = getattr(runtime, graph_type)()
    call()
    runtime.synchronize()
    with runtime.graph(graph):
        call()
    return graph


def l2(actual, expected):
    norm = expected.float().norm().item()
    error = (actual.float() - expected.float()).norm().item()
    return error / norm if norm else (0.0 if error == 0 else float("inf"))


def compare_outputs(outputs, reference, comparison):
    ref_codes, ref_scales = reference
    restored = ref_codes.float() * ref_scales[:, None]
    arms = {}
    for name, (codes, scales) in outputs.items():
        error = l2(codes.float() * scales[:, None], restored)
        scale_error = l2(scales, ref_scales)
        zero_row = not codes[0].any().item() and scales[0].item() == 0
        arms[name] = dict(restored_l2=error if math.isfinite(error) else None,
                          scale_l2=scale_error if math.isfinite(scale_error) else None,
                          reference_code_differences=(codes != ref_codes).sum().item(),
                          zero_row_exact=zero_row,
                          passed=error < 0.01 and zero_row and bool((scales >= 0).all()))
    passed = all(row["passed"] for row in arms.values())
    result = {"comparison": comparison, "arms": arms}
    if "previous" in outputs:
        codes, scales = outputs["candidate"]
        old_codes, old_scales = outputs["previous"]
        result["frozen_codes_equal"] = torch.equal(old_codes, codes)
        result["frozen_scales_equal"] = torch.equal(old_scales, scales)
        if comparison == "exact":
            passed = passed and result["frozen_codes_equal"] and result["frozen_scales_equal"]
    return {**result, "passed": passed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("npu", "cuda", "musa"))
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--implementation", choices=("auto", "portable", "specialized"), default="auto")
    parser.add_argument("--previous", help="Frozen standalone portable/swiglu.py for graph A/B")
    parser.add_argument("--comparison", choices=("contract", "exact"), default="contract",
                        help="Check each arm against PyTorch; exact also requires matching codes and scales")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.comparison == "exact" and not args.previous:
        parser.error("--comparison exact needs --previous")
    if min(args.rows, args.width, args.repeats) < 1:
        parser.error("rows, width and repeats must be positive")
    if args.device in ("npu", "musa"):
        importlib.import_module("torch_" + args.device)
    runtime = getattr(torch, args.device)
    rng = torch.Generator().manual_seed(47)
    real = torch.randn((args.rows, args.width * 2), generator=rng).to(getattr(torch, args.dtype))
    real[0].zero_()
    # Inputs differ between capture and replay. All device pointers stay fixed.
    x = torch.zeros_like(real, device=args.device)
    runs = {}
    functions = {"candidate": lambda value, out: swiglu_int8(value, out=out, implementation=args.implementation)}
    if args.previous:
        functions["previous"] = load_previous(args.previous)
    for name, function in functions.items():
        outputs = (torch.empty((args.rows, args.width), dtype=torch.int8, device=args.device),
                   torch.empty(args.rows, dtype=torch.float32, device=args.device))
        graph = capture(runtime, args.device, lambda: function(x, out=outputs))
        runs[name] = (graph, outputs)
    x.copy_(real)
    runtime.synchronize()
    times = {name: [] for name in runs}
    for index in range(args.repeats + 1):
        order = list(runs) if index % 2 == 0 else list(reversed(runs))
        for name in order:
            start = time.perf_counter_ns()
            runs[name][0].replay()
            runtime.synchronize()
            if index:
                times[name].append((time.perf_counter_ns() - start) / 1e6)
    outputs = {name: tuple(t.cpu() for t in buffers) for name, (_, buffers) in runs.items()}
    comparison = compare_outputs(outputs, swiglu_int8_reference(real), args.comparison)
    launcher = select_swiglu(x, *runs["candidate"][1], args.implementation)
    result = dict(device=args.device, rows=args.rows, width=args.width, dtype=args.dtype,
                  launcher=launcher.__module__ + "." + launcher.__name__,
                  graph_wall_ms={key: statistics.median(values) for key, values in times.items()})
    result.update(comparison["arms"]["candidate"])
    result.update(comparison)
    print(json.dumps(result, allow_nan=False), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
