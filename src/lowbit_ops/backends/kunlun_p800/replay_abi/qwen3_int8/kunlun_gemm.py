"""Kunlun scheduling for the shared signed-code W8A8 interface."""

import os

import torch
import triton
import triton.language as tl

from backends.kunlun_p800 import prefill_projection_runtime as prefill_projection
from portable.int8_dot import expanded_int8_dot, restore_kunlun_int8_units
from portable.int8_dot import use_kunlun_native_int8 as _use_native_int8


@triton.jit
def _rectangular_gemm(a, w, sa, sw, out, experts,
                      N: tl.constexpr, K: tl.constexpr,
                      WE: tl.constexpr, WN: tl.constexpr, WK: tl.constexpr,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                      ROUTED: tl.constexpr, DIRECT_ACCUMULATE: tl.constexpr = False,
                      NATIVE_INT8: tl.constexpr = False, SHARED_INPUT_TILE: tl.constexpr = False,
                      SHORT_TILE: tl.constexpr = False):
    mt, nt = tl.program_id(0), tl.program_id(1)
    lanes = tl.arange(0, BM)
    rows = mt * BM + lanes
    input_rows = lanes if SHARED_INPUT_TILE else rows
    cols = nt * BN + tl.arange(0, BN)
    expert = tl.load(experts + mt) if ROUTED else 0
    if NATIVE_INT8:
        acc = tl.zeros((BM, BN), tl.int32)
    else:
        acc = tl.zeros((BM, BN), tl.float32)
    if SHORT_TILE:
        source_row = 0 if SHARED_INPUT_TILE else mt
        left_row = tl.make_block_ptr(a + source_row * K, (1, K), (K, 1), (0, 0), (BM, BK), (1, 0))
    for offset in range(K // BK):
        depth = offset * BK + tl.arange(0, BK)
        if SHORT_TILE:
            left = tl.load(left_row, boundary_check=(0,), padding_option="zero")
            left_row = tl.advance(left_row, (0, BK))
        else:
            left = tl.load(a + input_rows[:, None] * K + depth[None, :])
        right = tl.load(w + expert * WE + cols[:, None] * WN + depth[None, :] * WK)
        if NATIVE_INT8:
            acc += tl.dot(left, tl.trans(right), out_dtype=tl.int32)
        elif DIRECT_ACCUMULATE:
            acc = expanded_int8_dot(left, tl.trans(right), acc)
        else:
            acc += expanded_int8_dot(left, tl.trans(right))
    if SHORT_TILE:
        step_a = tl.load(sa + source_row).to(tl.float32)
    else:
        step_a = tl.load(sa + input_rows).to(tl.float32)[:, None]
    step_w = tl.load(sw + expert * N + cols).to(tl.float32)
    value = acc.to(tl.float32)
    if NATIVE_INT8:
        # Compensate for the normalized signed-code accumulator of this
        # XPU3 lowering before applying the caller's quantization steps.
        value = restore_kunlun_int8_units(value)
    value = value * step_a * step_w[None, :]
    if SHORT_TILE:
        row_out = tl.make_block_ptr(out + mt * N, (1, N), (N, 1), (0, nt * BN), (BM, BN), (1, 0))
        tl.store(row_out, value.to(out.dtype.element_ty), boundary_check=(0,))
    else:
        tl.store(out + rows[:, None] * N + cols[None, :], value)


@triton.jit
def _p800_prefill_proj(a, w, sa, sw, out, n: tl.constexpr, k: tl.constexpr,
                       block_m: tl.constexpr, block_n: tl.constexpr,
                       scale_weights: tl.constexpr, column_major: tl.constexpr = False):
    m: tl.constexpr = 8192
    block_k: tl.constexpr = 1024
    row_start = tl.program_id(1 if column_major else 0) * block_m
    column_start = tl.program_id(0 if column_major else 1) * block_n
    rows = row_start + tl.arange(0, block_m)
    columns = column_start + tl.arange(0, block_n)
    a_tile = tl.make_block_ptr(a, (m, k), (k, 1), (row_start, 0), (block_m, block_k), (1, 0))
    w_tile = tl.make_block_ptr(w, (n, k), (k, 1), (column_start, 0), (block_n, block_k), (1, 0))
    acc = tl.zeros((block_m, block_n), tl.int32)
    for _ in range(k // block_k):
        left = tl.load(a_tile)
        right = tl.load(w_tile)
        acc = tl.dot(left, tl.trans(right), acc, out_dtype=tl.int32)
        a_tile = tl.advance(a_tile, (0, block_k))
        w_tile = tl.advance(w_tile, (0, block_k))
    step_a = tl.load(sa + rows).to(tl.float32)
    step_w = tl.load(sw + columns).to(tl.float32)
    # The P800 SDNN lowering normalizes the signed-code accumulator. QKV
    # applies the reciprocal to a vector of weight steps before broadcasting.
    value = acc.to(tl.float32)
    if scale_weights:
        step_w = restore_kunlun_int8_units(step_w)
        tile = tl.make_block_ptr(out, (m, n), (n, 1), (row_start, column_start),
                                 (block_m, block_n), (1, 0))
        value = value * step_a[:, None] * step_w[None, :]
        tl.store(tile, value.to(out.dtype.element_ty))
    else:
        value = restore_kunlun_int8_units(value) * step_a[:, None] * step_w[None, :]
        tl.store(out + rows[:, None] * n + columns[None, :], value)


@triton.jit
def _integer_rows(a, w, raw, routing, N: tl.constexpr, K: tl.constexpr,
                  AM: tl.constexpr, AK: tl.constexpr, WE: tl.constexpr, WN: tl.constexpr, WK: tl.constexpr,
                  BN: tl.constexpr, BK: tl.constexpr, INDEXED: tl.constexpr, SHARED_INPUT: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    expert = tl.load(routing + row).to(tl.int64) if INDEXED else 0
    a_row = 0 if SHARED_INPUT else row
    depth = tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.int32)
    for offset in range(K // BK):
        k = offset * BK + depth
        left = tl.load(a + a_row * AM + k * AK).to(tl.int32)
        right = tl.load(w + expert * WE + cols[:, None] * WN + k[None, :] * WK).to(tl.int32)
        acc += left[None, :] * right
    tl.store(raw + row * N + cols, tl.sum(acc, 1))


@triton.jit
def _scale_rows(raw, sa, sw, out, routing, N: tl.constexpr, RAW_N: tl.constexpr,
                OM: tl.constexpr, ON: tl.constexpr, BN: tl.constexpr,
                INDEXED: tl.constexpr, SHARED_INPUT: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    expert = tl.load(routing + row).to(tl.int64) if INDEXED else 0
    a_row = 0 if SHARED_INPUT else row
    step_a = tl.load(sa + a_row).to(tl.float32)
    value = tl.load(raw + row * RAW_N + cols, cols < N, 0).to(tl.float32)
    step_w = tl.load(sw + expert * N + cols, cols < N, 0).to(tl.float32)
    tl.store(out + row * OM + cols * ON, value * step_a * step_w, cols < N)


def _vector(a, w, sa, sw, out, routing=None, *, shared_input=False):
    n, k = w.shape[-2:]
    bn, bk = 4, min(64, triton.next_power_of_2(k))
    np, kp = triton.cdiv(n, bn) * bn, triton.cdiv(k, bk) * bk
    if np != n or kp != k:
        w = torch.nn.functional.pad(w, (0, kp - k, 0, np - n))
        if kp != k:
            a = torch.nn.functional.pad(a, (0, kp - k))
    weights_stride = w.stride() if w.ndim == 3 else (0, *w.stride())
    m = out.shape[0]
    raw = torch.empty((m, np), dtype=torch.int32, device=a.device)
    indexed = routing is not None
    _integer_rows[(m, np // bn)](
        a, w, raw, routing, np, kp, *a.stride(), *weights_stride, bn, bk, indexed, shared_input,
    )
    scale_tile = min(128, triton.next_power_of_2(n))
    _scale_rows[(m, triton.cdiv(n, scale_tile))](
        raw, sa, sw, out, routing, n, np, *out.stride(), scale_tile, indexed, shared_input,
    )
    return out


def _short_matrix(a, w, sa, sw, out, routing=None):
    """Use one rectangular SDNN tile per Decode row or expert route."""
    m, n = out.shape
    k = a.shape[1]
    bm, bn, bk = 16, 256, 256
    # A single-token Gate/Up reuses the activation across routes.
    shared_input = a.shape[0] == 1 and m > 1
    weight_strides = w.stride() if w.ndim == 3 else (0, *w.stride())
    native_int8 = _use_native_int8()
    if (os.environ.get("FLAGOS_P800_DECODE_DIRECT_TILE") == "1" and native_int8
            and out.dtype == torch.bfloat16 and a.is_contiguous() and sa.is_contiguous()
            and out.is_contiguous() and a.shape[0] in (1, m)):
        _rectangular_gemm[(m, n // bn)](
            a, w, sa, sw, out, routing,
            n, k, *weight_strides, bm, bn, bk, routing is not None,
            NATIVE_INT8=True, SHARED_INPUT_TILE=shared_input, SHORT_TILE=True,
        )
        return out

    codes = torch.nn.functional.pad(a.unsqueeze(1), (0, 0, 0, bm - 1))
    steps = torch.nn.functional.pad(sa.reshape(-1, 1), (0, bm - 1))
    product = torch.empty((m * bm, n), dtype=out.dtype, device=a.device)
    _rectangular_gemm[(m, n // bn)](
        codes.reshape(-1, k), w, steps.reshape(-1), sw, product, routing,
        n, k, *weight_strides, bm, bn, bk, routing is not None,
        NATIVE_INT8=native_int8, SHARED_INPUT_TILE=shared_input,
    )
    out.copy_(product[::bm])
    return out


def dense(a, w, sa, sw, out):
    m, k = a.shape
    n = w.shape[0]
    if (m == 8192 and (n, k) in ((2048, 4096), (5120, 2048)) and _use_native_int8()
            and a.is_contiguous() and w.is_contiguous() and out.is_contiguous()):
        qkv = n == 5120
        block_m, block_n = (256, 128) if qkv else (128, 256)
        active = prefill_projection.MODE != "stock" and out.dtype == torch.bfloat16
        verify = active and prefill_projection.MODE == "verify"
        stock_grid = (m // block_m, n // block_n)
        if active and qkv and prefill_projection.try_qkv(a, w, sa, sw, out):
            if verify:
                reference = torch.empty_like(out)
                _p800_prefill_proj[stock_grid](
                    a, w, sa, sw, reference, n, k, block_m, block_n, True,
                    isCloseMemoryAsync=False, num_stages=3, enable_fp_fusion=False,
                )
                prefill_projection.check("qkv", reference, out)
            return out
        column_major = active and not qkv
        grid = stock_grid[::-1] if column_major else stock_grid
        _p800_prefill_proj[grid](
            a, w, sa, sw, out, n, k, block_m, block_n, qkv, column_major,
            isCloseMemoryAsync=False, num_stages=3 if qkv else 2, enable_fp_fusion=False,
        )
        if column_major:
            prefill_projection.count("o")
            if verify:
                reference = torch.empty_like(out)
                _p800_prefill_proj[stock_grid](
                    a, w, sa, sw, reference, n, k, block_m, block_n, False,
                    isCloseMemoryAsync=False, num_stages=2, enable_fp_fusion=False,
                )
                prefill_projection.check("o", reference, out)
        return out
    if m <= 8 and n % 256 == 0 and k % 256 == 0:
        return _short_matrix(a, w, sa, sw, out)
    use_wide_tile = m >= 128 and m % 128 == 0 and n % 128 == 0 and k % 256 == 0
    bm, bn, bk = (128, 128, 256) if use_wide_tile else (64, 64, 128)
    if m % bm or n % bn or k % bk or not (a.is_contiguous() and out.is_contiguous()):
        return _vector(a, w, sa, sw, out)
    _rectangular_gemm[(m // bm, n // bn)](
        a, w, sa, sw, out, None, n, k, 0, *w.stride(), bm, bn, bk, False,
        DIRECT_ACCUMULATE=use_wide_tile,
        NATIVE_INT8=use_wide_tile and _use_native_int8(),
    )
    return out


def grouped(a, w, sa, sw, ends, tile_ends, out, block_m):
    e, n, k = w.shape
    rows = torch.arange(out.shape[0], device=a.device, dtype=torch.int32)
    input_experts = torch.searchsorted(ends, rows, right=True, out_int32=True)
    use_wide_tile = block_m == 32 and out.shape[0] >= 128 and n % 256 == 0 and k % 256 == 0
    bn, bk = (256, 256) if use_wide_tile else (64, 128)
    if n % bn or k % bk:
        return _vector(a, w, sa, sw, out, input_experts)
    tiles = min(out.shape[0], triton.cdiv(out.shape[0], block_m) + e - 1)
    padded_m = tiles * block_m
    tile_ids = torch.arange(tiles, device=a.device, dtype=torch.int32)
    experts = torch.searchsorted(tile_ends, tile_ids, right=True, out_int32=True).clamp_max(e - 1)
    row_starts = torch.nn.functional.pad(ends[:-1], (1, 0))
    tile_starts = torch.nn.functional.pad(tile_ends[:-1], (1, 0))
    starts = row_starts.index_select(0, experts)
    first_tiles = tile_starts.index_select(0, experts)
    lane = torch.arange(block_m, device=a.device, dtype=torch.int32)
    source = (starts[:, None] + (tile_ids - first_tiles)[:, None] * block_m + lane).reshape(-1)
    # Padded lanes participate in the matrix tile but their outputs are never read.
    source = source.clamp(0, a.shape[0] - 1)
    padded_codes = a.index_select(0, source)
    padded_steps = sa.reshape(-1).index_select(0, source)
    product = torch.empty((padded_m, n), dtype=out.dtype, device=a.device)
    _rectangular_gemm[(tiles, n // bn)](
        padded_codes, w, padded_steps, sw, product, experts, n, k, *w.stride(), block_m, bn, bk, True,
        DIRECT_ACCUMULATE=use_wide_tile,
        NATIVE_INT8=use_wide_tile and _use_native_int8(),
    )
    packed_rows = tile_starts.index_select(0, input_experts) * block_m + rows
    packed_rows -= row_starts.index_select(0, input_experts)
    torch.index_select(product, 0, packed_rows, out=out)
    return out


def indexed(a, w, sa, sw, expert_ids, out):
    n, k = w.shape[-2:]
    if out.shape[0] <= 8 and n % 256 == 0 and k % 256 == 0:
        return _short_matrix(a, w, sa, sw, out, expert_ids)
    return _vector(a, w, sa, sw, out, expert_ids, shared_input=a.shape[0] == 1)
