"""Measure vendor Q quantization with the project's zero-row scale."""
import argparse
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
import torch_npu
import triton
import triton.language as tl
from triton.compiler import CompiledKernel

from profile_av_qdq import publish
from profile_p_pack import timed_arms
from quant_attention import cache
from run_vendor_full import profile
from verify_headwise import FIXTURE_SHA, capture
from verify_prefix import setup
from verify_input_reduction import check_arm, quantize_nearest_even, reference


TLE_ARMS = ("rounded64", "native_clamp")
ARMS = (*TLE_ARMS, "cann", "cann_zero_fixed")
FACTORY_SHA = {
    "fp16": "5f53f342037810e6bc49db94ed83c0988c83d8109e7550c6d1217ab91e404bc5",
    "bf16": "95415ccd241540e008124a46f60d6dd3ae8b60f5cb66219d68a0e399e82cef8d",
}


@triton.jit
def fix_zero_scales(scales, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    values = tl.load(scales + row)
    tl.store(scales + row, tl.where(values == 0.0, 1.0, values))


def link_kernel(compiled, binary, destination):
    raw = binary.read_bytes()
    destination.write_bytes(raw)
    files = {key: path for key, path in compiled.metadata_group.items() if key.endswith(".json")}
    files[destination.name] = str(destination)
    linked = CompiledKernel(compiled.src, files, sha256(raw).hexdigest())
    assert linked.asm["npubin"] == raw
    return linked


def run_dtype(out, report, fixture, dtype):
    (q, _, _), _, _, _, _, _ = setup(fixture, dtype)
    tokens, heads, width = q.shape
    rows = tokens * heads
    assert (tokens, heads, width) == (8192, 16, 128) and q.is_contiguous()
    targets = {name: cache._empty_token_rows(q, 8) for name in TLE_ARMS}
    native_outputs = {}
    options = dict(num_warps=4, multibuffer=False, enable_fp_fusion=False)
    grid = (rows // 64, 1, 1)
    baseline = targets["rounded64"]
    compiled = quantize_nearest_even.warmup(q, baseline.codes, baseline.scales, width, 64, grid=grid, **options)
    label = "fp16" if dtype == torch.float16 else "bf16"
    factory_digest = sha256(compiled.asm["npubin"]).hexdigest()
    assert factory_digest == FACTORY_SHA[label], (label, factory_digest)
    dir_out = out / label
    dir_out.mkdir()
    paths = {"native_clamp": Path(f"/native/{label}_native_clamp.o")}
    kernels = {name: link_kernel(compiled, path, dir_out / (name + ".npubin")) for name, path in paths.items()}

    def call(name):
        if name.startswith("cann"):
            codes, scales = torch_npu.npu_dynamic_quant(q.view(rows, width))
            if name == "cann_zero_fixed":
                fix_zero_scales[(rows // 1024, 1, 1)](scales, 1024, num_warps=4, multibuffer=False)
            native_outputs[name] = codes, scales
            return
        buf = targets[name]
        if name in kernels:
            kernels[name][grid](q, buf.codes, buf.scales, width, 64)
        else:
            quantize_nearest_even[grid](q, buf.codes, buf.scales, width, 64, **options)

    checks = {}
    stage = {"checks": checks, "profiles": {},
             "binary_sha256": {arm: sha256(path.read_bytes()).hexdigest() for arm, path in paths.items()},
             "factory_binary_sha256": factory_digest}
    report["trials"][str(dtype)] = stage
    calls = {name: partial(call, name) for name in ARMS}
    graphs = {name: capture(fn) for name, fn in calls.items()}

    def validate(case):
        for graph in graphs.values():
            graph()
        torch.npu.synchronize()
        ref_codes, ref_scales = reference(q)
        existing = targets["rounded64"]
        base_codes, base_scales = existing.codes.cpu(), existing.scales.cpu()
        dequant_reference = ref_codes.to(torch.float64) * ref_scales[..., None]
        ref_norm = torch.linalg.vector_norm(dequant_reference)
        result = {}
        for name in graphs:
            output = native_outputs[name] if name.startswith("cann") else (targets[name].codes, targets[name].scales)
            pytorch = check_arm(output, ref_codes, ref_scales)
            project = check_arm(output, base_codes, base_scales)
            if name in TLE_ARMS:
                assert pytorch["nonfinite_scales"] == pytorch["zero_scale_count"] == 0
                assert pytorch["max_code_delta"] <= 1 and pytorch["max_scale_relative_delta"] < 1e-6, (name, case, pytorch)
                assert project["max_code_delta"] <= 1 and project["max_scale_relative_delta"] < 1e-6, (name, case, project)
            codes = output[0].cpu().reshape_as(ref_codes)
            scales = output[1].cpu().reshape_as(ref_scales)
            dequant = codes.to(torch.float64) * scales[..., None]
            error = float(torch.linalg.vector_norm(dequant - dequant_reference) / ref_norm)
            domain = bool((codes >= -127).all() and (scales > 0).all() and scales.isfinite().all())
            result[name] = {"pytorch": pytorch, "project_64_row": project,
                            "relative_l2": error, "code_scale_domain": domain,
                            "zero_row_scale": float(scales[0, 0]) if case == "zero_and_rounding_midpoints" else None}
            if name == "cann_zero_fixed":
                result[name]["eligible"] = error < 0.01 and domain
                if case == "zero_and_rounding_midpoints":
                    assert scales[0, 0] == 1.0 and (codes[0, 0] == 0).all()
            if name in kernels:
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
    if dtype == torch.float16:
        subset = q.view(-1, width)[:6]
        saved = subset.clone()
        maxima = torch.tensor([1651, 1778, 1905], dtype=torch.float32) / 1024
        midpoint = torch.arange(127, dtype=torch.float32) + 0.5
        values = torch.cat((maxima[:, None], (maxima[:, None] / 127) * midpoint[None, :]), dim=1)
        signed = torch.cat((values, -values)).to(dtype=dtype, device=q.device)
        subset.copy_(signed)
        validate("multiple_midpoints_for_exceptional_rows")
        subset.copy_(saved)
    validate("restored_same_graph")
    stage["native_exact"] = {
        arm: all(result[arm]["exact"] for result in checks.values())
        for arm in graphs if arm in kernels
    }
    stage["samples_ms"] = timed_arms(graphs, rounds=16)
    stage["median_ms"] = {name: median(values) for name, values in stage["samples_ms"].items()}
    publish(out, report, "cann_query_latency", {"dtype": str(dtype), "median_ms": stage["median_ms"]})
    if dtype == torch.float16:
        for name in graphs:
            stage["profiles"][name] = profile(out / name, calls[name], "PipeUtilization")
    stage["completed"] = True
    publish(out, report, "cann_query_completed", {"dtype": str(dtype)})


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
