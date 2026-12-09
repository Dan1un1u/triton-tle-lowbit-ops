"""Measure wave-local row reductions and aligned SwiGLU access on BW1000."""

import argparse
import json
from pathlib import Path
import re

import torch
import triton
import triton.language as tl
from triton.runtime.errors import HSACOError

from bench_five import DEVICE, FP16, paired, rms_reference, validate
from portable.rmsnorm import rmsnorm_bf16
from portable.swiglu import _swiglu_round_codes
from row_bandwidth_probe import _silu_rows, _stream_rms


@triton.jit
def _norm_and_encode(X, Residual, Gamma, Y, R, Q, Scale,
                     WIDTH: tl.constexpr, ROW_TILE: tl.constexpr, EPS: tl.constexpr):
    rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    cols = tl.arange(0, WIDTH)
    offset = rows[:, None] * WIDTH + cols[None, :]
    x = tl.load(X + offset).to(tl.float32)
    residual = tl.load(Residual + offset).to(tl.float32)
    total = x + residual
    tl.store(R + offset, total.to(tl.bfloat16))
    rms_inv = tl.rsqrt(tl.sum(total * total, axis=1) * (1.0 / WIDTH) + EPS)
    unit = (total * rms_inv[:, None]).to(tl.bfloat16).to(tl.float32)
    gain = tl.load(Gamma + cols).to(tl.float32)
    normalized = (unit * gain[None, :]).to(tl.bfloat16)
    tl.store(Y + offset, normalized)
    value = normalized.to(tl.float32)
    scale = tl.max(tl.abs(value), axis=1) * (1.0 / 127.0)
    divisor = tl.where(scale > 0.0, scale, 1.0)
    reciprocal = 1.0 / divisor
    ratio = value * reciprocal[:, None]
    ratio += tl.fma(-ratio, divisor[:, None], value) * reciprocal[:, None]
    tl.store(Q + offset, _swiglu_round_codes(ratio))
    tl.store(Scale + rows, scale)


@triton.jit
def _swiglu_chunks(X, Y, R: tl.constexpr, C: tl.constexpr,
                   STRIPS: tl.constexpr, INTERLEAVE: tl.constexpr):
    i = tl.program_id(0)
    part = tl.program_id(1)
    if INTERLEAVE:
        c = part * C + tl.arange(0, C)
        row = i * R + tl.arange(0, R)
    else:
        c = (i % STRIPS) * C + tl.arange(0, C)
        row = (i // STRIPS) * R + tl.arange(0, R)
    off = row[:, None] * 1536 + c[None, :]
    g = tl.load(X + off).to(tl.float32)
    u = tl.load(X + off + 768).to(tl.float32)
    numerator = g * u
    inverse = 1.0 / (1.0 + tl.exp(-g))
    tl.store(Y + row[:, None] * 768 + c[None, :], numerator * inverse)


def describe(kernel):
    asm = kernel.asm.get("amdgcn", "")
    return dict(vgpr=kernel.n_regs, shared_bytes=int(kernel.metadata.shared),
                lds_ops=len(re.findall(r"\bds_(?:read|write)", asm)),
                vmem_ops=len(re.findall(r"\b(?:global|buffer)_(?:load|store)", asm)))


def measure(name, baseline, control, candidate, out, expected):
    try:
        kernel = candidate()

        def run_candidate():
            candidate()
            return out

        result, observed = paired(
            {"reference": baseline, "shared": control, "candidate": run_candidate},
            burst=4, rounds=7,
        )
        actual = observed["candidate"]
        if isinstance(actual, tuple):
            y, residual, codes, scales = actual
            y_ref, r_ref, codes_ref, scales_ref = expected
            result["l2"] = validate(name, codes.float() * scales[:, None], codes_ref.float() * scales_ref[:, None])
            result["floating_l2"] = validate(name, y, y_ref)
            result["residual_bitwise"] = torch.equal(residual, r_ref)
            result["codes_different"] = int(torch.count_nonzero(codes != codes_ref))
            result["scale_max_difference"] = float((scales - scales_ref).abs().amax())
            if not result["residual_bitwise"]:
                raise RuntimeError("Fused residual must round to the exact BF16 value")
        else:
            result["l2"] = validate(name, actual, expected)
        med = result["median_us"]
        result["speedup"] = med["reference"] / med["candidate"]
        result["assembly"] = describe(kernel)
    except (RuntimeError, ValueError, triton.CompilationError, HSACOError) as error:
        result = {"error": str(error)}
    print("BW1000_WAVE_ROWS", name, json.dumps({k: v for k, v in result.items() if k != "samples_us"}), flush=True)
    return result


def rmsnorm_fp16():
    from vllm import _custom_ops

    n, width = 8192, 2048
    host = torch.randn((n, width), generator=torch.Generator().manual_seed(7042), dtype=FP16)
    host[0].zero_()
    gain = torch.linspace(.7, 1.3, width).half()
    x, gamma = host.to(DEVICE), gain.to(DEVICE)
    ref = rms_reference(host, gain)
    fp16, shared, out = (torch.empty_like(x) for _ in range(3))
    eps = 1e-6

    def baseline():
        _custom_ops.rms_norm(fp16, x, gamma, eps)
        return fp16

    def control():
        _stream_rms[(n,)](x, gamma, shared, n, 1, "", "", False,
                          num_warps=4, enable_fp_fusion=False)
        return shared

    results = {}
    for tile, warps, groups, serial in (
        (1, 1, n, False), (2, 1, n // 2, False), (4, 1, n // 4, False),
        (1, 2, n, False), (2, 2, n // 2, False), (4, 2, n // 4, False),
        (4, 1, 1024, True), (4, 1, 1280, False), (8, 2, 640, False),
    ):
        def launch():
            return _stream_rms[(groups,)](x, gamma, out, n, tile, "", "", serial,
                                           num_warps=warps, enable_fp_fusion=False)

        name = f"r{tile}-w{warps}-p{groups}-serial{int(serial)}"
        results[name] = measure(name, baseline, control, launch, out, ref)
    return results


def rmsnorm_w8a8():
    n, width = 8192, 2048
    gen = torch.Generator(device=DEVICE).manual_seed(221)
    x = torch.randn((n, width), device=DEVICE, dtype=torch.bfloat16, generator=gen)
    r = torch.randn((n, width), device=DEVICE, dtype=torch.bfloat16, generator=gen)
    x[0].zero_()
    r[0].zero_()
    gamma = torch.linspace(.7, 1.3, width, device=DEVICE).bfloat16()
    out = (
        torch.empty_like(x), torch.empty_like(x), torch.empty_like(x, dtype=torch.int8),
        torch.empty((n,), dtype=torch.float32, device=DEVICE),
    )
    eps = 1e-6
    residual = x.float() + r.float()
    unit = (residual * torch.rsqrt(residual.square().mean(-1, keepdim=True) + eps)).bfloat16()
    weighted = (unit.float() * gamma.float()).bfloat16()
    value = weighted.float()
    scale = value.abs().amax(-1) / 127.0
    code = (value / torch.where(scale > 0, scale, 1.0)[:, None]).round().clamp(-127, 127).to(torch.int8)
    ref = weighted, residual.bfloat16(), code, scale

    def control():
        y, res, (codes, scales) = rmsnorm_bf16(x, gamma, eps, residual=r, quantize=True)
        return y, res, codes, scales

    result = {}
    for tile, warps in ((1, 1), (2, 1), (4, 1), (1, 2), (2, 2), (4, 2), (4, 4), (8, 4)):
        def launch():
            return _norm_and_encode[(n // tile,)](x, r, gamma, *out, width, tile, eps,
                                                   num_warps=warps, enable_fp_fusion=False)

        name = f"r{tile}-w{warps}"
        result[name] = measure(name, control, control, launch, out, ref)
    return result


def swiglu_fp16():
    from aiter import silu_and_mul

    n, width = 65536, 768
    gen = torch.Generator(device=DEVICE).manual_seed(6695)
    x = torch.randn((n, 2 * width), generator=gen, dtype=FP16, device=DEVICE)
    x[0].zero_()
    gate, up = x.float().chunk(2, dim=-1)
    ref = (gate * torch.sigmoid(gate) * up).half()
    del gate, up
    fp16, shared, out = (torch.empty((n, width), dtype=FP16, device=DEVICE) for _ in range(3))

    def baseline():
        silu_and_mul(fp16, x)
        return fp16

    def control():
        _silu_rows[(n * width // 4096,)](x, shared, n * width, 4096, True, False, "", "",
                                       num_warps=8, enable_fp_fusion=False)
        return shared

    results = {}
    variants = ((8, 256, 4), (16, 256, 4), (16, 256, 8), (8, 128, 2), (32, 128, 8), (16, 64, 4))
    for block_rows, cols, warps in variants:
        for interleave in (False, True):
            strips = width // cols
            grid = (n // block_rows, strips) if interleave else (n // block_rows * strips, 1)

            def launch():
                return _swiglu_chunks[grid](x, out, block_rows, cols, strips, interleave,
                                            num_warps=warps, enable_fp_fusion=False)

            name = f"r{block_rows}-c{cols}-w{warps}-interleave{int(interleave)}"
            results[name] = measure(name, baseline, control, launch, out, ref)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    report = {}
    for func in (rmsnorm_fp16, rmsnorm_w8a8, swiglu_fp16):
        report[func.__name__] = func()
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
