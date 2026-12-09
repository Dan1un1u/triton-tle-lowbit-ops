"""Fuse Qwen3 BF16 residual RMSNorm's INT8 write into local QKV tiles."""

import argparse
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl
from triton.runtime.errors import HSACOError, OutOfResources

from lowbit_ops.backends.hygon_bw1000.gemm import scaled_projection
from lowbit_ops.backends.hygon_bw1000.production.bench_five import DEVICE, paired, validate
from lowbit_ops.ops.rmsnorm.kernels import _rmsnorm
from lowbit_ops.backends.hygon_bw1000.production.qkv_block_pointer_panels_probe import panel
from lowbit_ops.backends.hygon_bw1000.production.residual_norm_layout_probe import reference


ROWS, WIDTH, OUTPUT, PANEL = 8192, 2048, 5120, 64
EPS = 1.0e-6


@triton.jit
def _rmsnorm_tile_panel(X, Residual, Gamma, Codes, Scale, NextResidual, Normalized,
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


@triton.jit
def _tile_panel_gemm(
    X, W, SX, SW, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GM: tl.constexpr, GN: tl.constexpr, PACKED_X: tl.constexpr, PACKED_W: tl.constexpr,
):
    index = tl.program_id(0)
    nt: tl.constexpr = N // BN
    tl.static_assert((M // BM) % GM == 0 and nt % GN == 0)
    group = index // (GM * GN)
    local = index % (GM * GN)
    first_m = (group // (nt // GN) * GM + local % GM) * BM
    first_n = (group % (nt // GN) * GN + local // GM) * BN
    if PACKED_X:
        a = tl.make_block_ptr(X, (K // BK * M, BK), (BK, 1), (first_m * (K // BK), 0), (BM, BK), (1, 0))
    else:
        a = tl.make_block_ptr(X, (M, K), (K, 1), (first_m, 0), (BM, BK), (1, 0))
    if PACKED_W:
        b = tl.make_block_ptr(W, (BK, K // BK * N), (1, BK), (0, first_n), (BK, BN), (0, 1))
    else:
        b = tl.make_block_ptr(W, (K, N), (1, K), (0, first_n), (BK, BN), (0, 1))
    total = tl.zeros((BM, BN), tl.int32)
    for _ in tl.range(K // BK):
        total = tl.dot(tl.load(a), tl.load(b), total, out_dtype=tl.int32)
        if PACKED_X:
            a = tl.advance(a, (BM, 0))
        else:
            a = tl.advance(a, (0, BK))
        if PACKED_W:
            b = tl.advance(b, (0, N))
        else:
            b = tl.advance(b, (BK, 0))
    i = first_m + tl.arange(0, BM)
    j = first_n + tl.arange(0, BN)
    value = total.to(tl.float32) * tl.load(SX + i)[:, None] * tl.load(SW + j)[None, :]
    tl.store(Y + i[:, None] * N + j[None, :], value)


def make_inputs(seed):
    generator = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn((ROWS, WIDTH), device=DEVICE, dtype=torch.bfloat16, generator=generator)
    residual = torch.randn((ROWS, WIDTH), device=DEVICE, dtype=torch.bfloat16, generator=generator)
    x[0].zero_()
    residual[0].zero_()
    gain = (.7 + .6 * torch.rand((WIDTH,), device=DEVICE, generator=generator)).bfloat16()
    weights = torch.randint(-127, 128, (OUTPUT, WIDTH), device=DEVICE, dtype=torch.int8, generator=generator)
    ws = .013 + .012 * torch.rand((OUTPUT,), device=DEVICE, generator=generator)
    wp = panel(weights, PANEL).contiguous()
    return x, residual, gain, weights, ws, wp


def compare(inputs, settings, rounds):
    warps, pack_pairs, cache, skew, tile_rows = settings
    x, residual, gain, weights, ws, wp = inputs
    full = lambda shape,dtype: torch.empty(shape, dtype=dtype, device=DEVICE)
    row = full(x.shape, torch.int8), full((ROWS,), torch.float32), torch.empty_like(x), torch.empty_like(x)
    blocked = full((ROWS//tile_rows, WIDTH//PANEL, tile_rows, PANEL), torch.int8), full((ROWS,), torch.float32), torch.empty_like(x), torch.empty_like(x)
    current_y, new_y = (full((ROWS, OUTPUT), torch.bfloat16) for _ in range(2))

    def norm_current():
        _rmsnorm[(ROWS,)](x, residual, gain, *row, WIDTH, EPS, True, True, True,
                          num_warps=4, enable_fp_fusion=False)
        return row

    def norm_panel():
        _rmsnorm_tile_panel[(ROWS,)](x, residual, gain, *blocked, ROWS, WIDTH, PANEL, EPS, pack_pairs, cache, skew, tile_rows,
                                num_warps=warps, enable_fp_fusion=False)
        return blocked

    def project_current():
        return scaled_projection(row[0], weights, row[1], ws, output_dtype=torch.bfloat16, out=current_y)

    def project_panel():
        _tile_panel_gemm[(ROWS//tile_rows*(OUTPUT//256),)](
            blocked[0], wp, blocked[1], ws, new_y, ROWS, OUTPUT, WIDTH,
            tile_rows, 256, PANEL, 4, 5, True, True, num_warps=8, num_stages=2,
            kpack=2, enable_fp_fusion=False,
        )
        return new_y

    def current():
        norm_current()
        return project_current()

    def candidate():
        norm_panel()
        return project_panel()

    current()
    candidate()
    raw, _ = paired(
        dict(norm_current=norm_current, norm_panel=norm_panel, combined_current=current, combined_panel=candidate,
             project_current=project_current, project_panel=project_panel),
        burst=5, rounds=rounds,
    )
    current()
    candidate()
    actual_codes = blocked[0].transpose(1, 2).contiguous().view(ROWS, WIDTH)
    if not (torch.equal(actual_codes, row[0]) and all(torch.equal(a, b) for a,b in zip(row[1:], blocked[1:]))):
        raise RuntimeError("The packed RMSNorm changed the code values, scales or BF16 outputs")
    if not torch.equal(new_y, current_y):
        raise RuntimeError("The packed QKV output differs from the current QKV")
    if torch.count_nonzero(new_y[0]).item():
        raise RuntimeError("The zero input row did not remain zero")
    raw["norm_codes_bitwise"] = True
    raw["qkv_bitwise"] = True
    raw["settings"] = settings
    raw["intermediate_code_count"] = actual_codes.numel()
    raw["output_count"] = new_y.numel()
    result = raw["median_us"]
    raw["combined_saved_us"] = result["combined_current"] - result["combined_panel"]
    return raw, (blocked, new_y)


def correctness(inputs, chosen):
    x, residual, gain, weights, ws, _ = inputs
    blocked, y = chosen
    norm, res, codes, scales = reference(x, residual, gain, EPS)
    code_ref = codes.to(torch.int8)
    edges = blocked[0].transpose(1, 2).contiguous().view(ROWS, WIDTH)
    rho = {"normalized": validate("normalized", blocked[3], norm),
           "next_residual": validate("residual", blocked[2], res),
           "codes_restored": validate("restored rms codes", edges.float()*blocked[1][:,None],
                                     code_ref.float()*scales[:,None])}
    chunks = zip(code_ref.split(1024,dim=1), weights.split(1024,dim=1),strict=True)
    a,b = next(chunks)
    exact = torch.mm(a.float(), b.float().T).int()
    for a,b in chunks:
        exact.add_(torch.mm(a.float(), b.float().T).int())
    fp = (exact.float() * scales[:,None] * ws).bfloat16()
    rho["qkv_bf16"] = validate("QKV PyTorch reference", y, fp)
    return rho


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    assert triton.runtime.driver.active.get_current_target().arch == "gfx936"
    states = tuple((4, pairs, cache, skew, tile_rows)
                   for tile_rows in (256,128)
                   for pairs,cache,skew in ((False,"",0),(True,"",0),(True,".cs",0),(True,"",16)))
    records = {"tuning": {}, "confirmation": {}}
    a = make_inputs(7231)

    def save():
        args.out.write_text(json.dumps(records, indent=2)+"\n")

    for i, setting in enumerate(states):
        try:
            stat, _ = compare(a, setting, 9)
        except (RuntimeError, ValueError, triton.CompilationError, HSACOError, OutOfResources) as error:
            stat = {"settings": setting, "error": str(error)[-2000:]}
        records["tuning"][str(i)] = stat
        save()
        print("RMS_QKV_TILE_PANEL", i, stat.get("median_us"), stat.get("combined_saved_us"), stat.get("error"), flush=True)
    valid = sorted((idx for idx,r in records["tuning"].items() if "combined_saved_us" in r),
                   key=lambda idx: -records["tuning"][idx]["combined_saved_us"])[:2]
    if not valid:
        raise RuntimeError("No numerically valid QKV fusion configuration")
    for i in valid:
        runs = []
        for seed in (14771, 19042, 26101):
            b = make_inputs(seed)
            run, tensors = compare(b, states[int(i)], 15)
            run["l2"] = correctness(b, tensors)
            runs.append(run)
        saved = [r["combined_saved_us"] for r in runs]
        records["confirmation"][i] = dict(runs=runs, median_us_saved=statistics.median(saved), min_us_saved=min(saved))
        print("RMS_QKV_TILE_PANEL_CONFIRMED", i, saved, flush=True)
        save()


if __name__ == "__main__":
    main()
