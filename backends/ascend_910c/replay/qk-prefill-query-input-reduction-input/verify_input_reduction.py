"""Compare reducing Q magnitudes before or after widening to FP32."""
import argparse
import re
from functools import partial
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton
import triton.language as tl
from triton.experimental.tle import language as tle
from triton.compiler.errors import MLIRCompilationError

from profile_av_qdq import publish
from profile_p_pack import timed_arms
from quant_attention import cache
from run_vendor_full import profile
from verify_headwise import FIXTURE_SHA, capture
from verify_prefix import setup


TLE_ARMS = {"rounded32": 32, "rounded64": 64, "reduced32": 32, "reduced64": 64, "reduced128": 128}
ARMS = (*TLE_ARMS, "cann")


@triton.jit
def quantize_nearest_even(source, codes, scales, WIDTH: tl.constexpr, ROW_TILE: tl.constexpr):
    rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    columns = tl.arange(0, WIDTH)
    address = rows[:, None] * WIDTH + columns[None, :]
    value = tle.load(source + address, is_async=False).to(tl.float32)
    max_abs = tl.max(tl.abs(value), axis=1)
    scale = tl.where(max_abs > 0, tl.div_rn(max_abs, 127.0), 1.0)
    scaled = tl.div_rn(value, scale[:, None])
    # The 2^23 binade has unit spacing throughout the bounded INT8 range.
    nearest = (scaled + 12582912.0) - 12582912.0
    quant = tl.maximum(tl.minimum(nearest, 127.0), -127.0).to(tl.int8)
    tl.store(codes + address, quant)
    tl.store(scales + rows, scale)


@triton.jit
def quantize_reduce_input(source, codes, scales, WIDTH: tl.constexpr, ROW_TILE: tl.constexpr):
    rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    columns = tl.arange(0, WIDTH)
    address = rows[:, None] * WIDTH + columns[None, :]
    raw = tle.load(source + address, is_async=False)
    # Max and abs require no extra significand bits for these input values.
    max_abs = tl.max(tl.abs(raw), axis=1).to(tl.float32)
    scale = tl.where(max_abs > 0, tl.div_rn(max_abs, 127.0), 1.0)
    value = raw.to(tl.float32)
    scaled = tl.div_rn(value, scale[:, None])
    nearest = (scaled + 12582912.0) - 12582912.0
    quant = tl.maximum(tl.minimum(nearest, 127.0), -127.0).to(tl.int8)
    tl.store(codes + address, quant)
    tl.store(scales + rows, scale)


def reference(q):
    source = q.cpu().float()
    max_abs = source.abs().amax(dim=-1)
    scale = torch.where(max_abs > 0, max_abs / torch.full_like(max_abs, 127), 1.0)
    code = torch.round(source / scale[..., None]).clamp(-127, 127).to(torch.int8)
    return code, scale


def check_arm(dst, ref_codes, ref_scales):
    codes, scales = (t.cpu() for t in dst)
    scales = scales.reshape_as(ref_scales)
    codes = codes.reshape_as(ref_codes)
    code_delta = (codes.to(torch.int16) - ref_codes).abs()
    scale_delta = (scales - ref_scales).abs()
    finite = scales.isfinite()
    relative_scale_delta = scale_delta / ref_scales.abs().clamp_min(torch.finfo(torch.float32).tiny)
    return {"same_codes": int((codes == ref_codes).sum()), "same_scales": int((scales == ref_scales).sum()),
            "codes": codes.numel(), "scales": scales.numel(), "max_code_delta": int(code_delta.max()),
            "zero_scale_count": int((scales == 0).sum()), "nonfinite_scales": int((~finite).sum()),
            "max_scale_absolute_delta": float(scale_delta[finite].max()) if finite.any() else None,
            "max_scale_relative_delta": float(relative_scale_delta[finite].max()) if finite.any() else None}


def run_dtype(out, report, fixture, dtype):
    (q, _, _), _, _, _, _, _ = setup(fixture, dtype)
    tokens, heads, width = q.shape
    rows = tokens * heads
    assert (tokens, heads, width) == (8192, 16, 128) and q.is_contiguous()
    targets = {name: cache._empty_token_rows(q, 8) for name in TLE_ARMS}
    native_outputs = []
    options = dict(num_warps=4, multibuffer=False)

    def call(name):
        if name == "cann":
            native_outputs[:] = torch_npu.npu_dynamic_quant(q.view(rows, width))
            return
        tile = TLE_ARMS[name]
        buf = targets[name]
        assert rows % tile == 0
        if name.startswith("reduced"):
            quantize_reduce_input[(rows // tile, 1, 1)](
                q, buf.codes, buf.scales, width, tile, enable_fp_fusion=False, **options)
        else:
            quantize_nearest_even[(rows // tile, 1, 1)](
                q, buf.codes, buf.scales, width, tile, enable_fp_fusion=False, **options)

    checks = {}
    stage = {"checks": checks, "profiles": {}, "compile_limits": {}}
    report["trials"][str(dtype)] = stage
    calls = {name: partial(call, name) for name in ARMS}
    graphs = {}
    for name, fn in calls.items():
        print("FLAGOS_Q_QUANT_CAPTURE", str(dtype), name, flush=True)
        try:
            fn()
            torch.npu.synchronize()
        except MLIRCompilationError as exc:
            issue = re.search(r"ub overflow, requires (\d+) bits while (\d+) bits available", str(exc))
            if not name.startswith("reduced"):
                raise
            stage["compile_limits"][name] = (
                {"required_bits": int(issue[1]), "available_bits": int(issue[2])}
                if issue is not None else {"compiler_error": str(exc)[-1200:]}
            )
            continue
        graphs[name] = capture(fn)
    assert {"rounded32", "rounded64"}.issubset(graphs), stage["compile_limits"]

    def validate(case):
        for graph in graphs.values():
            graph()
        torch.npu.synchronize()
        ref_codes, ref_scales = reference(q)
        existing = targets["rounded64"]
        base_codes, base_scales = existing.codes.cpu(), existing.scales.cpu()
        result = {}
        for name in graphs:
            output = native_outputs if name == "cann" else (targets[name].codes, targets[name].scales)
            pytorch = check_arm(output, ref_codes, ref_scales)
            project = check_arm(output, base_codes, base_scales)
            if name in TLE_ARMS:
                assert pytorch["nonfinite_scales"] == pytorch["zero_scale_count"] == 0
                assert pytorch["max_code_delta"] <= 1 and pytorch["max_scale_relative_delta"] < 1e-6, (name, case, pytorch)
                assert project["max_code_delta"] <= 1 and project["max_scale_relative_delta"] < 1e-6, (name, case, project)
            result[name] = {"pytorch": pytorch, "project_64_row": project}
            if name.startswith("reduced"):
                exact = project["same_codes"] == project["codes"] and project["same_scales"] == project["scales"]
                result[name]["exact"] = exact
                if not exact:
                    actual, expected = output[0].cpu().flatten(), base_codes.flatten()
                    mismatched = (actual != expected).nonzero().flatten()
                    points = mismatched[:16].tolist()
                    values = q.cpu().view(-1, width)
                    max_abs = values.abs().amax(-1)
                    result[name]["mismatch_witnesses"] = [
                        [float(values[i // width, i % width]), float(max_abs[i // width]),
                         int(actual[i]), int(expected[i])] for i in points
                    ]
        checks[case] = result

    validate("nominal")
    saved = q[0, :3].clone()
    q[0, :3].zero_()
    values_cpu = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, -2.5], dtype=dtype)
    values = values_cpu.to(q.device)
    q[0, 1, 0] = 127
    q[0, 1, 1:7] = values
    q[0, 1, 7:13] = torch.nextafter(values_cpu, torch.full_like(values_cpu, -float("inf"))).to(q.device)
    q[0, 1, 13:19] = torch.nextafter(values_cpu, torch.full_like(values_cpu, float("inf"))).to(q.device)
    q[0, 2, 0] = -127
    q[0, 2, 1:7] = -values
    validate("zero_and_rounding_midpoints")
    q[0, :3].copy_(saved)
    scale_stress = q[0, 3:5].clone()
    q[0, 3].fill_(torch.finfo(dtype).tiny * 128)
    q[0, 4].fill_(torch.finfo(dtype).max / 128)
    validate("finite_scale_limits")
    q[0, 3:5].copy_(scale_stress)
    significands = 1024 if dtype == torch.float16 else 128
    ties = q[:significands // heads].view(significands, width)
    saved_ties = ties.clone()
    maxima = (1.0 + torch.arange(significands, dtype=torch.float32) / significands).to(dtype)
    half = maxima * 0.5
    smaller = torch.nextafter(half, torch.zeros_like(half))
    larger = torch.nextafter(half, torch.full_like(half, float("inf")))
    witnesses = torch.stack((maxima, -maxima, half, -half, smaller, -smaller, larger, -larger), dim=-1)
    ties.zero_()
    ties[:, :witnesses.shape[1]].copy_(witnesses.to(q.device))
    validate("half_max_for_every_significand")
    ties.copy_(saved_ties)
    validate("restored_same_graph")
    stage["reduced_exact"] = {
        arm: all(result[arm]["exact"] for result in checks.values())
        for arm in graphs if arm.startswith("reduced")
    }
    stage["samples_ms"] = timed_arms(graphs, rounds=16)
    stage["median_ms"] = {name: median(values) for name, values in stage["samples_ms"].items()}
    publish(out, report, "q_input_reduction_latency", {"dtype": str(dtype), "median_ms": stage["median_ms"]})
    if dtype == torch.float16:
        for name in graphs:
            stage["profiles"][name] = profile(out / name, calls[name], "PipeUtilization")
    stage["completed"] = True
    publish(out, report, "q_input_reduction_completed", {"dtype": str(dtype)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--fixture", type=Path, default=Path("/fixture/replay-inputs.pt"))
    args = cli.parse_args()
    args.output.mkdir()
    torch.npu.set_device(0)
    report = {"device": torch.npu.get_device_name(), "fixture_sha256": FIXTURE_SHA, "trials": {}}
    with torch.inference_mode():
        for dtype in (torch.float16, torch.bfloat16):
            run_dtype(args.output, report, args.fixture, dtype)
