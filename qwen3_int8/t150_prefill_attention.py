"""Paged INT8 QK and selectable PV precision for TianGai Qwen3 prefill."""

import math
import os
from dataclasses import dataclass
from functools import cache

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from quant_attention.attention import _load_page_tile, _merge_attention
from quant_attention.cache import _round_and_clamp, view_reserved_kv_page
from quant_attention.kernel_utils import load_codes, program_ranges
from quant_attention.tensors import QuantizedRows


_QUERY_LOADS = {"masked": 0, "unmasked": 1, "packed": 2}


@dataclass(frozen=True)
class TransposedValuePages:
    """Logical [page, token, head, dim] view of token-contiguous head storage."""

    codes: torch.Tensor
    scales: torch.Tensor
    width: int = 128
    bits: int = 8


def view_transposed_value_pages(plane):
    pages = view_reserved_kv_page(plane, bits=8)
    if pages.codes.shape[1:] != (128, 2, 128) or not _is_t150(plane.device):
        return pages
    codes = pages.codes.as_strided(pages.codes.shape, (pages.codes.stride(0), 1, 16384, 128))
    return TransposedValuePages(codes, pages.scales)


def logical_value_pages(value):
    if isinstance(value, TransposedValuePages):
        return QuantizedRows(value.codes.contiguous(), value.scales.contiguous(), value.width, value.bits)
    return value


@triton.jit
def _quantize_grouped_rows(value):
    maximum = tl.max(tl.abs(value), axis=1)
    scale = tl.where(maximum > 0, maximum * (1.0 / 127.0), 1.0)
    return _round_and_clamp(value, scale[:, None], 127.0), scale


@triton.jit
def _quantize_prefill_query(source, codes, scales, TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr):
    group = tl.program_id(1)
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    token = rows // 8
    head = group * 8 + rows % 8
    column = tl.arange(0, 128)
    value = tl.load(source + token[:, None] * TOKEN_STRIDE + head[:, None] * HEAD_STRIDE + column[None, :])
    value = value.to(tl.float32)
    quantized, scale = _quantize_grouped_rows(value)
    physical_row = group * 65536 + rows
    tl.store(codes + physical_row[:, None] * 128 + column[None, :], quantized)
    tl.store(scales + physical_row, scale)


def quantize_prefill_query(source: torch.Tensor) -> QuantizedRows:
    """Write each KV head's query codes and scales into consecutive rows."""
    if source.shape != (8192, 16, 128) or source.stride(-1) != 1 or not source.is_floating_point():
        raise ValueError("expected floating [8192, 16, 128] queries with a contiguous last dimension")
    codes = torch.empty((2, 8192, 8, 128), device=source.device, dtype=torch.int8)
    scales = torch.empty((2, 8192, 8), device=source.device, dtype=torch.float32)
    _quantize_prefill_query[(2048, 2)](source, codes, scales, source.stride(0), source.stride(1), num_warps=4)
    return QuantizedRows(codes, scales, 128, 8)


@triton.jit
def _write_prefill_kv(key, value, slots, k_codes, v_codes, k_scales, v_scales,
                      PAGES: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
                      KC: tl.constexpr, VC: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
                      ROWS: tl.constexpr, TRANSPOSED: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    token, head = rows // 2, rows % 2
    column = tl.arange(0, 128)
    slot = tl.load(slots + token, token < ROWS, -1)
    valid = (slot >= 0) & (slot < PAGES * 128)
    key_row = token * KT + head * KH
    value_row = token * VT + head * VH
    xk = tl.load(key + key_row[:, None] + column[None, :], valid[:, None], 0.0).to(tl.float32)
    xv = tl.load(value + value_row[:, None] + column[None, :], valid[:, None], 0.0).to(tl.float32)
    k_int8, k_scale = _quantize_grouped_rows(xk)
    v_int8, v_scale = _quantize_grouped_rows(xv)
    page = slot.to(tl.int64) // 128
    dest_row = slot % 128 * 2 + head
    dst = dest_row[:, None] * 128 + column[None, :]
    tl.store(k_codes + page[:, None] * KC + dst, k_int8, valid[:, None])
    if TRANSPOSED:
        v_dst = head[:, None] * 16384 + column[None, :] * 128 + slot[:, None] % 128
    else:
        v_dst = dst
    tl.store(v_codes + page[:, None] * VC + v_dst, v_int8, valid[:, None])
    tl.store(k_scales + page * KS + dest_row, k_scale, valid)
    tl.store(v_scales + page * VS + dest_row, v_scale, valid)


def write_prefill_kv(key, value, slots, k_cache, v_cache):
    """Write K and V together when the projected rows and page layout are supported."""
    rows = key.size(0)
    transposed = isinstance(v_cache, TransposedValuePages)
    if (key.shape != (rows, 2, 128) or value.shape != key.shape
            or (not transposed and rows != 8192)
            or any(x.stride(-1) != 1 or not x.is_floating_point() for x in (key, value))
            or slots.shape != (rows,) or slots.dtype not in (torch.int32, torch.int64) or not slots.is_contiguous()
            or any(cache.bits != 8 or cache.codes.shape[1:] != (128, 2, 128) for cache in (k_cache, v_cache))
            or k_cache.codes.shape != v_cache.codes.shape
            or any(x.device != key.device for x in (value, slots, k_cache.codes, v_cache.codes))
            or not _is_t150(key.device)):
        return False
    if not rows:
        return True
    _write_prefill_kv[(triton.cdiv(rows * 2, 32),)](
        key, value, slots, k_cache.codes, v_cache.codes, k_cache.scales, v_cache.scales, k_cache.codes.size(0),
        *key.stride()[:2], *value.stride()[:2], k_cache.codes.stride(0), v_cache.codes.stride(0),
        k_cache.scales.stride(0), v_cache.scales.stride(0), rows, transposed, num_warps=4,
    )
    return True


def _matrix_load_resources(kernel):
    ttgir = kernel.asm.get("ttgir", "")
    return {
        "registers": kernel.n_regs,
        "spills": kernel.n_spills,
        "shared_bytes": kernel.metadata.shared,
        "operand_loads": [line.strip() for line in ttgir.splitlines()
                          if "ttg.local_load" in line and "#ttg.dot_op" in line],
    }


@triton.jit
def _dequantize_value_page(codes, scales, output, PAGES: tl.constexpr,
                           CODE_STRIDE: tl.constexpr, SCALE_STRIDE: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    page = tl.program_id(2)
    tokens = tile // 4 * 32 + tl.arange(0, 32)
    cols = tile % 4 * 32 + tl.arange(0, 32)
    values = tl.load(codes + page * CODE_STRIDE + (tokens[:, None] * 2 + head) * 128 + cols[None, :],
                     page < PAGES, 0).to(tl.float32)
    row_scale = tl.load(scales + page * SCALE_STRIDE + tokens * 2 + head, page < PAGES, 0.0)
    destination = (page * 2 + head) * 16384 + cols[None, :] * 128 + tokens[:, None]
    tl.store(output + destination, values * row_scale[:, None])


@triton.jit
def _stage_kv_tiles(keys, values, key_scales, value_scales, table, out_k, out_v, out_ks, out_vs,
                    PAGES: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
                    KS_STRIDE: tl.constexpr, VS_STRIDE: tl.constexpr, KEY_TILE: tl.constexpr,
                    DEQUANTIZE_V: tl.constexpr, TRANSPOSED: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    logical_page = tl.program_id(2)
    page = tl.load(table + logical_page)
    present = (page >= 0) & (page < PAGES)
    page = tl.where(present, page, 0).to(tl.int64)
    tokens = tile // 4 * 32 + tl.arange(0, 32)
    cols = tile % 4 * 32 + tl.arange(0, 32)
    input_row = tokens * 2 + head
    positions = input_row[:, None] * 128 + cols[None, :]
    key = tl.load(keys + page * K_STRIDE + positions, present, 0)
    v_pos = head * 16384 + cols[None, :] * 128 + tokens[:, None] if TRANSPOSED else positions
    value = tl.load(values + page * V_STRIDE + v_pos, present, 0).to(tl.float32)
    vs = tl.load(value_scales + page * VS_STRIDE + input_row, present, 0.0)
    if DEQUANTIZE_V:
        value *= vs[:, None]
    group = logical_page // (KEY_TILE // 128) * 2 + head
    slot = logical_page % (KEY_TILE // 128) * 128 + tokens
    base = group * KEY_TILE * 128
    tl.store(out_k + base + slot[:, None] * 128 + cols[None, :], key)
    tl.store(out_v + base + cols[None, :] * KEY_TILE + slot[:, None], value)
    if tile % 4 == 0:
        # Negative scales mark missing keys. Quantized keys have nonnegative scales.
        ks = tl.load(key_scales + page * KS_STRIDE + input_row, present, -1.0)
        tl.store(out_ks + group * KEY_TILE + slot, ks)
        tl.store(out_vs + group * KEY_TILE + slot, vs)


def _prepare_kv_tiles(k, v, table, context, block_keys, dequantize_value, pv_dtype):
    tiles = context // block_keys
    device = k.codes.device
    keys = torch.empty((tiles, 2, block_keys, 128), dtype=torch.int8, device=device)
    values = torch.empty((tiles, 2, 128, block_keys), dtype=pv_dtype, device=device)
    key_scales = torch.empty((tiles, 2, block_keys), dtype=torch.float32, device=device)
    value_scales = torch.empty_like(key_scales)
    _stage_kv_tiles[(16, 2, context // 128)](
        k.codes, v.codes, k.scales, v.scales, table, keys, values, key_scales, value_scales,
        k.codes.size(0), k.codes.stride(0), v.codes.stride(0), k.scales.stride(0), v.scales.stride(0),
        block_keys, dequantize_value, isinstance(v, TransposedValuePages), num_warps=4,
    )
    return keys, values, key_scales, value_scales


@triton.jit
def _page_step(
    q, q_scale, k_ptr, v_ptr, ks_ptr, vs_ptr, v_sum_ptr, table, page_index, kv_head, relative_query,
    row_max, row_sum, numerator,
    PAGES: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    KS_STRIDE: tl.constexpr, VS_STRIDE: tl.constexpr, CAUSAL_TAIL: tl.constexpr, PV_INT8: tl.constexpr,
    DEQUANTIZE_V: tl.constexpr, STAGED_KV: tl.constexpr, KEY_TILE: tl.constexpr, FIXED_SHIFT: tl.constexpr,
):
    columns = tl.arange(0, KEY_TILE)
    if STAGED_KV:
        present = True
        safe_page = page_index
        scale_row = kv_head * KEY_TILE + columns
        key_head_offset = kv_head * KEY_TILE * 128
    else:
        page = tl.load(table + page_index)
        present = (page >= 0) & (page < PAGES)
        safe_page = tl.where(present, page, 0).to(tl.int64)
        scale_row = columns * 2 + kv_head
        key_head_offset = kv_head * 128
    k = _load_page_tile(k_ptr, safe_page * K_STRIDE + key_head_offset, 0,
                         KEY_TILE, 128, 128 if STAGED_KV else 256, KEY_TILE, False)
    k_scale = tl.load(ks_ptr + safe_page * KS_STRIDE + scale_row)
    score = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
    if FIXED_SHIFT:
        v = _load_page_tile(v_ptr, safe_page * V_STRIDE + kv_head * KEY_TILE * 128, 0,
                           KEY_TILE, 128, 1, KEY_TILE, True)
    score *= q_scale[:, None] * k_scale[None, :]
    if CAUSAL_TAIL:
        score = tl.where(columns[None, :] <= relative_query[:, None], score, -float("inf"))
    if STAGED_KV and not FIXED_SHIFT:
        score = tl.where(k_scale[None, :] >= 0, score, -float("inf"))
    elif not STAGED_KV:
        score = tl.where(present, score, -float("inf"))
    if FIXED_SHIFT:
        next_max = row_max
        history = tl.full((q.shape[0],), 1.0, tl.float32)
        weights = tl.exp2(score)
        next_sum = row_sum + tl.sum(weights, axis=1)
    else:
        next_max = tl.maximum(row_max, tl.max(score, axis=1))
        anchor = tl.where(next_max == -float("inf"), 0.0, next_max)
        history = tl.exp2(row_max - anchor)
        weights = tl.exp2(score - anchor[:, None])
        next_sum = row_sum * history + tl.sum(weights, axis=1)
    if DEQUANTIZE_V:
        value_page = tl.where(present, safe_page, PAGES)
        weighted = weights
    else:
        value_page = safe_page
        v_scale = tl.load(vs_ptr + safe_page * VS_STRIDE + scale_row, present, other=0.0)
        weighted = weights * v_scale[None, :]
    if not FIXED_SHIFT:
        v = _load_page_tile(v_ptr, value_page * V_STRIDE + kv_head * KEY_TILE * 128, 0,
                             KEY_TILE, 128, 1, KEY_TILE, True)
    if PV_INT8:
        p_scale = tl.max(weighted, axis=1) * (1.0 / 255.0)
        safe_scale = tl.maximum(p_scale, 1.0e-30)
        codes = tl.minimum(tl.floor(weighted / safe_scale[:, None] + 0.5), 255.0)
        product = tl.dot((codes - 128.0).to(tl.int8), v, out_dtype=tl.int32)
        value_sum = tl.load(v_sum_ptr + (safe_page * 2 + kv_head) * 128 + columns)
        product = (product + 128 * value_sum[None, :]).to(tl.float32)
        numerator = numerator * history[:, None] + product * p_scale[:, None]
    else:
        numerator = tl.dot(weighted.to(v.dtype), v, numerator * history[:, None], out_dtype=tl.float32)
    return next_max, next_sum, numerator


@triton.jit
def _norm_bound_partials(codes, scales, output, ROWS: tl.constexpr, ALLOW_MISSING: tl.constexpr):
    r = tl.program_id(0) * 32 + tl.arange(0, 32)
    c = tl.arange(0, 128)
    value = tl.load(codes + r[:, None] * 128 + c[None, :], r[:, None] < ROWS, 0).to(tl.int32)
    scale = tl.load(scales + r, r < ROWS, 0.0)
    norm2 = tl.sum(value * value, axis=1).to(tl.float32) * scale * scale
    norm2 = tl.where((scale >= 0.0) & (scale <= 1.0e6), norm2, float("inf"))
    if ALLOW_MISSING:
        norm2 = tl.where(scale == -1.0, 0.0, norm2)
    tl.store(output + tl.program_id(0), tl.max(norm2, axis=0))


def _norm_bound(codes, scales, allow_missing):
    rows = scales.numel()
    partials = torch.empty(triton.cdiv(rows, 32), dtype=torch.float32, device=codes.device)
    _norm_bound_partials[(partials.numel(),)](codes, scales, partials, rows, allow_missing, num_warps=4)
    return partials.amax()


_tile_observations = []


# Capture the loaded module once, outside the measured launches.
from pathlib import Path as _SourcePath
from hashlib import sha256 as _sha256
SOURCE_SHA256 = _sha256(_SourcePath(__file__).read_bytes()).hexdigest()


def take_guard_observations():
    grouped = {}
    for context, flags in _tile_observations:
        grouped.setdefault(context, []).append(flags)
    _tile_observations.clear()
    result = {}
    for context, rows in grouped.items():
        flags = torch.cat(rows)
        result[context] = {
            "calls": len(rows),
            "tiles": flags.numel(),
            "rerun_tiles": int(flags.sum().item()),
        }
    return result


@triton.jit
def _prefill(
    q_ptr, k_ptr, v_ptr, qs_ptr, ks_ptr, vs_ptr, v_sum_ptr, table,
    partial, maxima, denominators, gate, check_flags,
    PAGES: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    KS_STRIDE: tl.constexpr, VS_STRIDE: tl.constexpr, SPLITS: tl.constexpr,
    FIRST_QUERY_PAGE: tl.constexpr, PAGES_PER_SPLIT: tl.constexpr,
    SCALE_LOG2: tl.constexpr, BLOCK_Q: tl.constexpr, LAST_SPLIT: tl.constexpr, PV_INT8: tl.constexpr,
    QUERY_LOAD: tl.constexpr, DEQUANTIZE_V: tl.constexpr, STAGED_KV: tl.constexpr, KEY_TILE: tl.constexpr,
    CHECK_MODE: tl.constexpr,
):
    FIXED_SHIFT: tl.constexpr = CHECK_MODE == 1
    enabled = True
    if CHECK_MODE:
        flag_idx = tl.program_id(0) * 2 + tl.program_id(1)
    if CHECK_MODE == 1:
        value_max = tl.load(gate)
        k_scale_min = tl.load(gate + 1)
        logit_bound = tl.load(gate + 2)
        enabled = (value_max <= 65504.0 / 127.0) & (k_scale_min >= 0.0) & (logit_bound <= 1024.0)
    if CHECK_MODE == 2:
        enabled = tl.load(check_flags + flag_idx) != 0
    if enabled:
        group = tl.program_id(1)
        split = SPLITS - 1 if LAST_SPLIT else tl.program_id(2)
        query_tile = tl.program_id(0)
        if STAGED_KV and LAST_SPLIT and SPLITS == 1 and KEY_TILE == 128:
            # Start the causal blocks with the longest history first.
            query_tile = tl.num_programs(0) - 1 - query_tile
        first_query = query_tile * (BLOCK_Q // 8)
        rows = tl.arange(0, BLOCK_Q)
        cols = tl.arange(0, 128)
        query_token = first_query + rows // 8
        output_row = query_token * 16 + group * 8 + rows % 8
        if QUERY_LOAD >= 2:
            q = _load_page_tile(q_ptr, group * 65536 * 128, query_tile * BLOCK_Q,
                                65536, 128, 128, BLOCK_Q, False)
        elif QUERY_LOAD == 1:
            q = tle.load(q_ptr + output_row[:, None] * 128 + cols[None, :], is_async=True)
        else:
            q = load_codes(q_ptr, output_row[:, None], cols[None, :], output_row[:, None] < 131072,
                           128, False, True)
        scale_row = group * 65536 + query_tile * BLOCK_Q + rows if QUERY_LOAD == 3 else output_row
        q_scale = tl.load(qs_ptr + scale_row) * SCALE_LOG2
        maximum = tl.full((BLOCK_Q,), -float("inf"), tl.float32)
        denominator = tl.zeros((BLOCK_Q,), tl.float32)
        numerator = tl.zeros((BLOCK_Q, 128), tl.float32)
        # Each query block is wholly inside one causal key tile.
        causal_page = FIRST_QUERY_PAGE + first_query // KEY_TILE
        begin = split * PAGES_PER_SPLIT
        end = causal_page if LAST_SPLIT else begin + PAGES_PER_SPLIT
        relative_query = query_token % KEY_TILE
        for page in range(begin, end):
            maximum, denominator, numerator = _page_step(
                q, q_scale, k_ptr, v_ptr, ks_ptr, vs_ptr, v_sum_ptr, table, page, group, relative_query,
                maximum, denominator, numerator, PAGES, K_STRIDE, V_STRIDE, KS_STRIDE, VS_STRIDE, False, PV_INT8,
                DEQUANTIZE_V, STAGED_KV, KEY_TILE, FIXED_SHIFT,
            )
        if LAST_SPLIT:
            maximum, denominator, numerator = _page_step(
                q, q_scale, k_ptr, v_ptr, ks_ptr, vs_ptr, v_sum_ptr, table, causal_page, group, relative_query,
                maximum, denominator, numerator, PAGES, K_STRIDE, V_STRIDE, KS_STRIDE, VS_STRIDE, True, PV_INT8,
                DEQUANTIZE_V, STAGED_KV, KEY_TILE, FIXED_SHIFT,
            )

        if CHECK_MODE == 1:
            # A finite sum bounds each nonnegative weight and the PV accumulator.
            row_safe = (denominator >= 8.470329472543003e-22) & (denominator <= 1.2089258196146292e24)
            tile_safe = tl.min(row_safe.to(tl.int32), axis=0) != 0
            tl.store(check_flags + flag_idx, (~tile_safe).to(tl.int8))
        data_row = output_row * SPLITS + split
        if SPLITS > 1:
            tl.store(maxima + data_row, maximum)
            tl.store(denominators + data_row, denominator)
        else:
            divisor = tl.where(denominator > 0.0, denominator, 1.0) if FIXED_SHIFT else tl.maximum(denominator, 1.0)
            numerator /= divisor[:, None]
        tl.store(partial + data_row[:, None] * 128 + cols[None, :], numerator)
    elif CHECK_MODE == 1:
        tl.store(check_flags + flag_idx, 1)


@cache
def _is_t150(device):
    return device.type == "cuda" and torch.cuda.get_device_name(device) == "Iluvatar BI-V150"


def prefill_attention(q, k, v, table, *, context, scale, out, pv_int8=False, keys_per_split=None,
                      block_queries=256, query_load="masked", dequantize_value=False,
                      stage_kv=False, block_keys=128, resources=None, tile_fallback=False):
    """Run paged prefill, with the guarded BF16 PV path for supported long blocks."""
    grouped_query = query_load == "grouped"
    query_shape = (2, 8192, 8, 128) if grouped_query else (8192, 16, 128)
    if (
        not _is_t150(q.codes.device) or context not in (8192, 16384, 24576, 32768)
        or q.codes.shape != query_shape or not q.codes.is_contiguous()
        or q.bits != 8 or k.bits != 8 or v.bits != 8
        or k.codes.shape != v.codes.shape or k.codes.shape[1:] != (128, 2, 128)
        or not k.codes.shape[0]
        or table.ndim != 2 or table.size(0) != 1 or table.size(1) < context // 128 or table.stride(1) != 1
        or table.dtype not in (torch.int32, torch.int64)
        or out.shape != (8192, 16, 128) or not out.is_contiguous()
        or out.dtype not in (torch.float16, torch.bfloat16)
        or any(t.device != q.codes.device for t in (k.codes, v.codes, table, out))
    ):
        return None

    if keys_per_split is None:
        keys_per_split = 16384 if context == 24576 else 8192
    if keys_per_split not in (8192, 16384, 32768):
        raise ValueError("the TianGai prefill kernel supports aligned 8K, 16K or 32K KV splits")
    if block_keys not in (128, 256) or (block_keys != 128 and not stage_kv):
        raise ValueError("TianGai prefill supports 128-key pages or staged 256-key tiles")
    if block_queries not in (128, 256, 512) or block_queries * block_keys > 65536:
        raise ValueError("unsupported TianGai query and key tile combination")
    if not stage_kv and isinstance(v, TransposedValuePages):
        v = logical_value_pages(v)
    if stage_kv and pv_int8:
        raise ValueError("staged KV requires floating PV")
    if dequantize_value and pv_int8:
        raise ValueError("pre-dequantized V requires floating PV")
    query = q.codes
    if query_load == "packed":
        query = query.view(8192, 2, 8, 128).transpose(0, 1).contiguous()
    splits = triton.cdiv(context, keys_per_split)
    rows = 8192 * 16
    partial, maximum, denominator = out, out, out
    if splits > 1:
        partial = torch.empty((rows, splits, 128), dtype=torch.float32, device=out.device)
        maximum = torch.empty((rows, splits), dtype=torch.float32, device=out.device)
        denominator = torch.empty_like(maximum)
    if tile_fallback and not (
        context >= 24576 and stage_kv and dequantize_value and not pv_int8
        and splits == 1 and block_queries == 512 and block_keys == 128
    ):
        raise ValueError("tile fallback requires long, staged Q512 by K128 floating PV with one KV split")
    pv_dtype = torch.bfloat16 if tile_fallback else torch.float16
    key, key_scales, value_scales = k.codes, k.scales, v.scales
    if stage_kv:
        key, value, key_scales, value_scales = _prepare_kv_tiles(k, v, table, context, block_keys, dequantize_value, pv_dtype)
    elif dequantize_value:
        pages = v.codes.size(0)
        # The extra page is zero-filled and supplies V for missing entries in the page table.
        value = torch.empty((pages + 1, 2, 128, 128), device=out.device, dtype=torch.float16)
        _dequantize_value_page[(16, 2, pages + 1)](
            v.codes, v.scales, value, pages, v.codes.stride(0), v.scales.stride(0), num_warps=4,
        )
    else:
        value = v.codes.permute(0, 2, 3, 1).to(
            dtype=torch.int8 if pv_int8 else torch.float16, memory_format=torch.contiguous_format,
        )
    gate = out
    value_sums = value.sum(dim=-1, dtype=torch.int32) if pv_int8 else value
    grid_rows = rows // (block_queries * 2)
    num_warps = block_queries * block_keys // 4096
    check_flags = out
    if tile_fallback:
        logit_bound = (_norm_bound(query, q.scales, False) * _norm_bound(key, key_scales, True)).sqrt() * scale
        gate = torch.stack((value_scales.amax(), key_scales.amin(), logit_bound))
        check_flags = torch.empty((grid_rows * 2,), dtype=torch.int8, device=out.device)
    operands = (
        query, key, value, q.scales, key_scales, value_scales, value_sums, table, partial, maximum, denominator, gate, check_flags,
        k.codes.shape[0], key.stride(0), value.stride(0), key_scales.stride(0), value_scales.stride(0),
        splits, (context - 8192) // block_keys, keys_per_split // block_keys, scale * math.log2(math.e), block_queries,
    )
    load = 3 if grouped_query else _QUERY_LOADS[query_load]
    if splits > 1:
        prefix = _prefill[(grid_rows, 2, splits - 1)](
            *operands, False, pv_int8, load, dequantize_value, stage_kv, block_keys, 0,
            num_warps=num_warps, num_stages=1,
        )
        if resources is not None and "prefix" not in resources:
            resources["prefix"] = _matrix_load_resources(prefix)
    tail = _prefill[(grid_rows, 2, 1)](
        *operands, True, pv_int8, load, dequantize_value, stage_kv, block_keys, 1 if tile_fallback else 0,
        num_warps=num_warps, num_stages=1,
    )
    if tile_fallback:
        _prefill[(grid_rows, 2, 1)](
            *operands, True, pv_int8, load, dequantize_value, stage_kv, block_keys, 2,
            num_warps=num_warps, num_stages=1,
        )
        if os.environ.get("FLAGOS_PREFILL_RECORD_GUARD") == "1":
            _tile_observations.append((context, check_flags))
        if resources is not None and "tile_domain_check" not in resources:
            resources["tile_domain_check"] = {"tiles": check_flags.numel(), "rerun_tiles": int(check_flags.sum().item())}
    if resources is not None and "tail" not in resources:
        resources["tail"] = _matrix_load_resources(tail)
    if splits > 1:
        for start, programs in program_ranges(rows, on_npu=False):
            _merge_attention[(programs, 1, 1)](
                partial, maximum, denominator, out, start, 1, 128, 128, 128,
                splits, triton.next_power_of_2(splits), 128, False,
            )
    return out
