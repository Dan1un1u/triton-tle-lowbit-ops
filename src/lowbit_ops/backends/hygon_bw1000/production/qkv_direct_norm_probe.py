"""Compare the closed QKV input subgraph when the normalized BF16 tensor has no consumer."""

import argparse
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

from lowbit_ops.backends.hygon_bw1000.gemm import scaled_projection
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.ops.rmsnorm.kernels import _rmsnorm
from lowbit_ops.backends.hygon_bw1000.production.qkv_norm_tile_panels_probe import _tile_panel_gemm, make_inputs
from lowbit_ops.backends.hygon_bw1000.production.residual_norm_layout_probe import reference


ROWS, WIDTH, N, PANEL, ROW_TILE = 8192, 2048, 5120, 64, 256
EPS = 1.0e-6


@triton.jit
def _rmsnorm_direct_panel(X, Residual, Gamma, Codes, Scale, NextResidual, Normalized,
                   ROWS: tl.constexpr, WIDTH: tl.constexpr, PANEL: tl.constexpr, EPS: tl.constexpr,
                   PACK_PAIRS: tl.constexpr, CACHE: tl.constexpr, SWIZZLE: tl.constexpr, TILE_ROWS: tl.constexpr):
    row = tl.program_id(0)
    if SWIZZLE:
        row = row ^ ((row // SWIZZLE) % SWIZZLE)
    col = tl.arange(0, WIDTH)
    at = row * WIDTH + col
    source = tl.load(X + at).to(tl.float32) + tl.load(Residual + at).to(tl.float32)
    tl.store(NextResidual + at, source.to(tl.bfloat16))
    norm = tl.rsqrt(tl.sum(source * source, axis=0) * (1.0 / WIDTH) + EPS)
    unit = (source * norm).to(tl.bfloat16).to(tl.float32)
    result = (unit * tl.load(Gamma + col).to(tl.float32)).to(tl.bfloat16)
    if Normalized is not None:
        tl.store(Normalized + at, result)
    f = result.to(tl.float32)
    peak = tl.max(tl.abs(f), axis=0)
    ratio = f * (127.0 / tl.where(peak > 0.0, peak, 1.0))
    ratio = tl.maximum(-127.0, tl.minimum(127.0, ratio))
    code = ((ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000).to(tl.int8)
    if PACK_PAIRS:
        lo, hi = tl.split(tl.reshape(code.to(tl.uint8, bitcast=True), (WIDTH // 2, 2)))
        packed = lo.to(tl.uint16) | (hi.to(tl.uint16) << 8)
        word = tl.arange(0, WIDTH // 2)
        pw: tl.constexpr = PANEL // 2
        panel = row // TILE_ROWS * (WIDTH // PANEL) + word // pw
        dest = (panel * TILE_ROWS + row % TILE_ROWS) * pw + word % pw
        tl.store(Codes.to(tl.pointer_type(tl.uint16)) + dest, packed, cache_modifier=CACHE)
    else:
        panel = row // TILE_ROWS * (WIDTH // PANEL) + col // PANEL
        dest = (panel * TILE_ROWS + row % TILE_ROWS) * PANEL + col % PANEL
        tl.store(Codes + dest, code, cache_modifier=CACHE)
    tl.store(Scale + row, peak * (1.0 / 127.0))


def compare(data, rounds):
    x, residual, gain, weights, ws, wp = data

    def bank(tiled, norm_out):
        shape = (ROWS//ROW_TILE, WIDTH//PANEL, ROW_TILE, PANEL) if tiled else (ROWS, WIDTH)
        return (torch.empty(shape, dtype=torch.int8, device=DEVICE),
                torch.empty((ROWS,), dtype=torch.float32, device=DEVICE),
                torch.empty_like(x), torch.empty_like(x) if norm_out else None,
                torch.empty((ROWS, N), dtype=torch.bfloat16, device=DEVICE))

    legacy = bank(False, True)
    no_intermediate = bank(False, False)
    tile_panel, packed_pair = bank(True, False), bank(True, False)

    def fused(layout, row, packed=False):
        code, scale, next_residual, normalized, qkv = layout
        if row:
            _rmsnorm[(ROWS,)](x, residual, gain, code, scale, next_residual, normalized,
                              WIDTH, EPS, True, True, normalized is not None,
                              num_warps=4, enable_fp_fusion=False)
            scaled_projection(code, weights, scale, ws, output_dtype=torch.bfloat16, out=qkv)
        else:
            _rmsnorm_direct_panel[(ROWS,)](
                x, residual, gain, code, scale, next_residual, None, ROWS, WIDTH, PANEL, EPS,
                packed, ".cs" if packed else "", 0, ROW_TILE, num_warps=4, enable_fp_fusion=False,
            )
            _tile_panel_gemm[(ROWS//ROW_TILE * (N//256),)](
                code, wp, scale, ws, qkv, ROWS, N, WIDTH, ROW_TILE, 256, PANEL, 4, 5,
                True, True, num_warps=8, num_stages=2, kpack=2, enable_fp_fusion=False,
            )
        return next_residual, qkv

    names = ("with_bf16_intermediate", "row_direct", "tile_panel_direct", "tile_panel_pair")
    arms = dict(zip(names,
        (lambda: fused(legacy, True), lambda: fused(no_intermediate, True),
         lambda: fused(tile_panel, False), lambda: fused(packed_pair, False)), strict=True))
    samples, _ = paired(arms, burst=6, rounds=rounds)
    for call in arms.values():
        call()
    for name, layout in zip(names[1:], (no_intermediate, tile_panel, packed_pair), strict=True):
        codes = layout[0].transpose(1,2).contiguous().view(ROWS, WIDTH) if layout[0].ndim==4 else layout[0]
        if not (torch.equal(codes, legacy[0]) and torch.equal(layout[1], legacy[1])
                and torch.equal(layout[2], legacy[2]) and torch.equal(layout[4], legacy[4])):
            raise RuntimeError(f"{name} changed codes, scales, residual, or QKV")
    norm, r, code, scale = reference(x, residual, gain, EPS)
    a, b = code.split(1024,dim=1)
    left, right = weights.split(1024,dim=1)
    integer = torch.mm(a.float(), left.float().T).int()
    integer.add_(torch.mm(b.float(), right.float().T).int())
    reference_y = (integer.float() * scale[:,None] * ws).bfloat16()
    samples["qkv_relative_l2"] = validate("all QKV outputs", legacy[4], reference_y)
    samples["residual_relative_l2"] = validate("residual", legacy[2], r)
    samples["code_relative_l2"] = validate("restored codes", legacy[0].float()*legacy[1][:,None],
                                           code.float()*scale[:,None])
    samples["projection_bitwise"] = True
    samples["compared"] = legacy[4].numel()
    t = samples["median_us"]
    samples["saved_from_current"] = {k: t["with_bf16_intermediate"]-v for k,v in t.items() if k != "with_bf16_intermediate"}
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    records = {}
    for n in (4231, 7014, 29078):
        case = compare(make_inputs(n), rounds=17)
        records[str(n)] = case
        args.out.write_text(json.dumps(records,indent=2)+"\n")
        print("QKV_DIRECT_NORM",n,case["median_us"],case["saved_from_current"],
              case["qkv_relative_l2"],flush=True)
    print("QKV_DIRECT_CONFIRMED", {k:statistics.median(v["saved_from_current"][k] for v in records.values())
                                  for k in next(iter(records.values()))["saved_from_current"]}, flush=True)


if __name__ == "__main__":
    main()
