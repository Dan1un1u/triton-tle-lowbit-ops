"""Benchmark exact NR64 normalization with all row statistics in one NPU program."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from profile_av_qdq import digest, publish
from profile_p_pack import timed_arms
from quant_attention import softmax as smx
from quant_attention.reference import log2_softmax_reference, relative_l2
from quant_attention.tensors import dequantize_rows, quantize_rows


@triton.jit
def _exponents(codes, maximum, scale):
    distance = tl.maximum(maximum - codes.to(tl.int32), 0).to(tl.float32) * scale
    return smx._rounded_exponent(distance, True)


@triton.jit
def _normalize_nr64(exponent, twice):
    weight = ((127 - exponent) << 23).to(tl.float32, bitcast=True)
    prob = (twice.to(tl.float32) * weight * 0.5 + 0.5).to(tl.int32)
    return prob.to(tl.float32) * (1.0 / 255.0)


@triton.jit
def _nr64_scan_row(
    codes_ptr, scales_ptr, seeds_ptr, params_ptr, out_ptr, WIDTH: tl.constexpr, TILE: tl.constexpr,
    FUSE_OUTPUT: tl.constexpr, FLOAT_REDUCE: tl.constexpr,
):
    row = tl.program_id(0)
    row_codes = codes_ptr + row * WIDTH
    all_codes = tle.load(row_codes + tl.arange(0, WIDTH), is_async=False)
    maximum = tl.max(all_codes, axis=0).to(tl.int32)
    scale = tl.load(scales_ptr + row) * 1.4426950408889634
    total = tl.full((), 0, tl.int32)
    columns = tl.arange(0, TILE)
    for tile in range(WIDTH // TILE):
        codes = tle.load(row_codes + tile * TILE + columns, is_async=False)
        exponent = _exponents(codes, maximum, scale)
        weight = ((142 - exponent) << 23).to(tl.float32, bitcast=True)
        if FLOAT_REDUCE:
            # Small weights sum to <= 8192 * 2048 and large ones are exact multiples of 4096.
            small = tl.sum(tl.where(exponent >= 4, weight, 0.0), axis=0).to(tl.int32)
            large = tl.sum(tl.where(exponent < 4, weight * (1.0 / 4096.0), 0.0), axis=0).to(tl.int32)
            total = total + small + 4096 * large
        else:
            total = total + tl.sum(weight.to(tl.int32), axis=0)
    twice = smx._nr64_twice_probability(total, seeds_ptr)
    if FUSE_OUTPUT:
        for tile in range(WIDTH // TILE):
            offsets = tile * TILE + columns
            codes = tle.load(row_codes + offsets, is_async=False)
            exponent = _exponents(codes, maximum, scale)
            tl.store(out_ptr + row * WIDTH + offsets, _normalize_nr64(exponent, twice))
    else:
        tl.store(params_ptr + row * 16, maximum)
        tl.store(params_ptr + row * 16 + 1, twice)


@triton.jit
def _nr64_output_tile(codes_ptr, scales_ptr, params_ptr, out_ptr,
                      WIDTH: tl.constexpr, TILE: tl.constexpr):
    block = tl.program_id(0)
    tile, row = block % (WIDTH // TILE), block // (WIDTH // TILE)
    columns = tile * TILE + tl.arange(0, TILE)
    maximum = tl.load(params_ptr + row * 16)
    twice = tl.load(params_ptr + row * 16 + 1)
    scale = tl.load(scales_ptr + row) * 1.4426950408889634
    codes = tle.load(codes_ptr + row * WIDTH + columns, is_async=False)
    exponent = _exponents(codes, maximum, scale)
    tl.store(out_ptr + row * WIDTH + columns, _normalize_nr64(exponent, twice))


ARMS = {
    "row_stats": (8192, False, False),
    "row_fused": (8192, True, False),
    "row_fused_fp32_sum": (8192, True, True),
}


def profile_phases(work, name, run):
    profiler = torch_npu.profiler
    output = work / "traces" / name
    output.mkdir(parents=True)
    config = profiler._ExperimentalConfig(
        profiler_level=profiler.ProfilerLevel.Level2, aic_metrics=profiler.AiCMetrics.PipeUtilization,
        data_simplification=False,
    )
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          on_trace_ready=profiler.tensorboard_trace_handler(str(output)),
                          experimental_config=config) as capture:
        for _ in range(4):
            run()
            torch.npu.synchronize()
            capture.step()
    csv_path, = output.rglob("kernel_details.csv")
    with csv_path.open() as handle:
        events = list(csv.DictReader(handle))
    phases = {}
    for e in events:
        phases.setdefault(e["Name"], []).append(float(e["Duration(us)"]))
    return {"durations_us": {n: median(times) for n, times in phases.items()},
            "csv": str(csv_path.relative_to(work)), "sha256": digest(csv_path)}


def case_logits(rng, name):
    if name == "normal":
        return torch.randn((256, 32768), generator=rng)
    logits = 0.125 * torch.randn((256, 32768), generator=rng) - 16
    row = torch.arange(256)
    position = (row * 129 + 7) % 32768
    logits[row, position] = 16
    logits[row, (position + 113) % 32768] = 12
    return logits


@torch.inference_mode()
def main(work):
    work.mkdir()
    source_sha = digest(Path(smx.__file__))
    assert source_sha == "16ba4ef597b5c70dea6573909ae8f43d7dafb71107a4f1e223dfa76cb3293ef7"
    report = {"device": torch.npu.get_device_name(), "triton": triton.__version__, "input_bits": 8,
              "rows": 256, "width": 32768, "source_sha256": source_sha, "cases": {}, "profiles": {}}
    rng = torch.Generator().manual_seed(20261128)
    seeds = smx._nr64_seeds(torch.device("npu:0"))
    for case_name in ("peaked", "normal"):
        quant = quantize_rows(case_logits(rng, case_name).to("npu"), bits=8)
        expected = log2_softmax_reference(quant, nr64=True, output_dtype=torch.float16)
        dense = dequantize_rows(quant).half()
        vendor_out = torch.empty_like(dense)
        out = torch.empty_like(dense)
        params = torch.empty((256, 16), device=dense.device, dtype=torch.int32)

        def vendor():
            return torch.ops.aten._softmax.out(dense, -1, False, out=vendor_out)

        def original():
            return smx.log2_softmax(quant, nr64=True, out=out)

        arms = {"cann_fp16": vendor, "original": original}
        for name, (tile, fused, float_reduce) in ARMS.items():
            def call(tile=tile, fused=fused, float_reduce=float_reduce):
                _nr64_scan_row[(256,)](
                    quant.codes, quant.scales, seeds, params, out, 32768, tile, fused, float_reduce,
                    num_warps=4, multibuffer=False,
                )
                if not fused:
                    _nr64_output_tile[(256 * (32768 // tile),)](
                        quant.codes, quant.scales, params, out, 32768, tile, num_warps=4,
                    )

            arms[name] = call
        results = {"correctness": {}, "rejected": {}, "active_reference_rows": expected.ne(0).any(dim=-1).sum().item()}
        report["cases"][case_name] = results
        for name, call in tuple(arms.items()):
            try:
                call()
                torch.npu.synchronize()
                if name == "cann_fp16":
                    error = relative_l2(vendor_out, dense.float().softmax(-1).half())
                    assert error < 0.01, error
                    results["correctness"][name] = {"relative_l2": error}
                else:
                    equal = torch.equal(out, expected)
                    error = relative_l2(out, expected)
                    assert equal and error < 0.01, (name, error)
                    results["correctness"][name] = {"relative_l2": error, "bitwise_equal": equal}
                publish(work, report, "nr64_fused_correctness", {"case": case_name, "arm": name, "relative_l2": error})
            except Exception as exc:
                if name in ("original", "cann_fp16"):
                    raise
                del arms[name]
                results["rejected"][name] = f"{type(exc).__name__}: {exc}"
        samples = timed_arms(arms, rounds=32)
        results["samples_ms"] = samples
        results["median_ms"] = {name: median(times) for name, times in samples.items()}
        results["time_gate"] = {
            name: value <= 0.83 * results["median_ms"]["cann_fp16"]
            for name, value in results["median_ms"].items() if name != "cann_fp16"
        }
        publish(work, report, "nr64_fused_timing", {"case": case_name, **results["median_ms"]})
        if case_name == "peaked":
            for arm_name, run in arms.items():
                report["profiles"][arm_name] = profile_phases(work, arm_name, run)
    publish(work, report, "nr64_fused_done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    main(args.out)
