"""Measure the BW1000 FP16 row-op bandwidth floor and launch layouts."""

import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.runtime.errors import HSACOError

from bench_five import DEVICE, paired, rms_reference, validate
from row_kernels import rmsnorm_rows
from wave_rows_probe import _swiglu_chunks


@triton.jit
def _copy_bandwidth(X, Y, N: tl.constexpr, TILE: tl.constexpr):
    offset = tl.program_id(0) * TILE + tl.arange(0, TILE)
    value = tl.load(X + offset, offset < N, other=0)
    tl.store(Y + offset, value, offset < N)


@triton.jit
def _swiglu_roc_rcp(X, Y, ROWS: tl.constexpr, COLS: tl.constexpr, USE_NATIVE_RCP: tl.constexpr):
    pid = tl.program_id(0)
    strip: tl.constexpr = 768 // COLS
    row = pid // strip * ROWS + tl.arange(0, ROWS)
    col = pid % strip * COLS + tl.arange(0, COLS)
    start = row[:, None] * 1536 + col[None, :]
    gate = tl.load(X + start).to(tl.float32)
    up = tl.load(X + start + 768).to(tl.float32)
    denom = 1.0 + tl.exp(-gate)
    if USE_NATIVE_RCP:
        inv = tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [denom], dtype=tl.float32,
                                       is_pure=True, pack=1)
    else:
        inv = 1.0 / denom
    tl.store(Y + row[:, None] * 768 + col[None, :], (gate * up) * inv)


def measure(label, functions, reference):
    try:
        data, result = paired(functions, burst=6, rounds=9)
        data["l2"] = validate(label, result["candidate"], reference)
        data["speedup"] = data["median_us"]["fp16"] / data["median_us"]["candidate"]
        data["elements"] = result["candidate"].numel()
    except (RuntimeError, ValueError, triton.CompilationError, HSACOError) as error:
        data = {"error": str(error)}
    print("ROW_LAYOUT", label, json.dumps({k:v for k,v in data.items() if k!="samples_us"}), flush=True)
    return data


def copy_floor():
    for name, items in (("rmsnorm", 8192 * 2048), ("swiglu", 65536 * 1152)):
        x = torch.randn((items,), dtype=torch.float16, device=DEVICE)
        y, z = torch.empty_like(x), torch.empty_like(x)

        def copy():
            return y.copy_(x)

        for block, warps in ((1024, 4), (2048, 4), (4096, 4), (8192, 8), (16384, 8)):
            def candidate():
                _copy_bandwidth[(triton.cdiv(items, block),)](x, z, items, block, num_warps=warps)
                return z

            key = f"copy-{name}-b{block}-w{warps}"
            result = measure(key, {"fp16": copy, "candidate": candidate}, x)
            if "median_us" in result:
                result["bytes_per_copy"] = items * 4
                result["effective_gb_s"] = (items * 4) / result["median_us"]["candidate"] / 1000
            yield key, result


def rms_layouts():
    from vllm import _custom_ops

    rows, cols, eps = 8192, 2048, 1.0e-6
    source = torch.randn((rows, cols), dtype=torch.float16, generator=torch.Generator().manual_seed(7042))
    source[0].zero_()
    weight = torch.linspace(.7, 1.3, cols).half()
    expected = rms_reference(source, weight)
    x, gamma = source.to(DEVICE), weight.to(DEVICE)
    fp_out, old_out, new_out = (torch.empty_like(x) for _ in range(3))

    def fp16():
        _custom_ops.rms_norm(fp_out, x, gamma, eps)
        return fp_out

    def old():
        rmsnorm_rows[(rows,)](x, gamma, old_out, old_out, rows, cols, 1, eps, False,
                              num_warps=4, enable_fp_fusion=False)
        return old_out

    variants = (
        (1, 4, 2), (1, 4, 4), (1, 8, 2), (1, 8, 4), (2, 4, 2), (2, 8, 2),
        (4, 4, 2), (4, 8, 2), (4, 16, 2), (8, 8, 2), (8, 16, 2),
    )
    for tile, warps, wave_limit in variants:
        def candidate():
            rmsnorm_rows[(rows // tile,)](x, gamma, new_out, new_out, rows, cols, tile, eps, False,
                                          num_warps=warps, waves_per_eu=wave_limit, enable_fp_fusion=False)
            return new_out

        name = f"r{tile}-w{warps}-wave-limit{wave_limit}"
        yield name, measure(name, {"fp16":fp16, "triton":old, "candidate":candidate}, expected)


def swiglu_layouts(path):
    from aiter import silu_and_mul

    source = torch.load(path, map_location="cpu", weights_only=True)
    x = (source if torch.is_tensor(source) else source["gate_up"]).to(DEVICE, dtype=torch.float16).contiguous()
    rows, width = x.shape
    assert (rows, width) == (65536, 1536)
    gate, up = x.float().chunk(2, dim=-1)
    expected = (gate * torch.sigmoid(gate) * up).half()
    fp_out, old_out, new_out = (torch.empty_like(expected) for _ in range(3))

    def fp16():
        silu_and_mul(fp_out, x)
        return fp_out

    def old():
        _swiglu_chunks[(rows // 8 * 6, 1)](x, old_out, 8, 128, 6, False,
                                          num_warps=2, enable_fp_fusion=False)
        return old_out

    for row_tile, col_tile, warps in ((8,128,2),(16,128,4),(16,256,4),(8,256,4),(16,64,2)):
        for rcp in (False, True):
            def candidate():
                _swiglu_roc_rcp[(rows // row_tile * (768 // col_tile),)](
                    x, new_out, row_tile, col_tile, rcp, num_warps=warps, enable_fp_fusion=False,
                )
                return new_out

            name = f"r{row_tile}-c{col_tile}-w{warps}-rcp{int(rcp)}"
            yield name, measure(name, {"fp16":fp16,"triton":old,"candidate":candidate}, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--swiglu-replay", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(4)
    sweep = (("copy", copy_floor()), ("rmsnorm", rms_layouts()), ("swiglu", swiglu_layouts(args.swiglu_replay)))
    results = {}
    for op, trials in sweep:
        results[op] = {}
        for name, entry in trials:
            results[op][name] = entry
            args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
