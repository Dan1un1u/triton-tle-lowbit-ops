"""Batch per-token/head INT8 quantization for the BW1000 Prefill path."""

import torch
import triton
import triton.language as tl

from lowbit_ops.ops.attention.cache import _round_and_clamp, _validate_cache_write, _validate_source
from lowbit_ops.quantization.tensors import QuantizedRows


class MatrixKeyPages(QuantizedRows):
    """INT8 keys stored in HCU QK fragment order within each page."""


class MatrixValuePages(QuantizedRows):
    """INT8 values stored in HCU PV fragment order within each page."""


@triton.jit
def key_fragment_offset(slot, head, channel):
    """Byte within a 64-token page, including the native K lane permutation."""
    key = slot % 4 * 4 + slot % 16 // 4
    fragment = slot // 16 * 16 + channel // 8
    return head * 8192 + (fragment * 16 + key) * 8 + channel % 8


@triton.jit
def value_fragment_offset(slot, head, channel):
    """Byte within a 64-token page, ordered as native FP16 PV input fragments."""
    fragment = slot // 16 * 8 + channel // 16
    lane = slot % 16 // 4 * 16 + channel % 16
    return head * 8192 + (fragment * 64 + lane) * 4 + slot % 4


@triton.jit
def _restore_page(Codes, Out, STRIDE: tl.constexpr, IS_KEY: tl.constexpr):
    page = tl.program_id(0)
    row = tl.program_id(1) * 16 + tl.arange(0, 16)
    col = tl.arange(0, 128)
    if IS_KEY:
        address = key_fragment_offset((row // 4)[:, None], (row % 4)[:, None], col[None, :])
    else:
        address = value_fragment_offset((row // 4)[:, None], (row % 4)[:, None], col[None, :])
    values = tl.load(Codes + page.to(tl.int64) * STRIDE + address)
    tl.store(Out + (page.to(tl.int64) * 256 + row[:, None]) * 128 + col[None, :], values)


@triton.jit
def _encode_rows(Source, Slots, Codes, Scales,
                 TOKENS: tl.constexpr, HEADS: tl.constexpr, ROW_TILE: tl.constexpr,
                 TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
                 CAPACITY: tl.constexpr, PAGE: tl.constexpr,
                 CODE_PAGE_STRIDE: tl.constexpr, SCALE_PAGE_STRIDE: tl.constexpr,
                 VALUE_MMAC_LAYOUT: tl.constexpr = False, KEY_MMAC_LAYOUT: tl.constexpr = False):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    token, head = row // HEADS, row % HEADS
    active = token < TOKENS
    if PAGE:
        slot = tl.load(Slots + token, active, other=-1)
        active &= (slot >= 0) & (slot < CAPACITY)
        page = slot.to(tl.int64) // PAGE
        in_page = (slot % PAGE) * HEADS + head
        code_offset = page * CODE_PAGE_STRIDE + in_page * 128
        scale_offset = page * SCALE_PAGE_STRIDE + in_page
    else:
        code_offset = row * 128
        scale_offset = row
    col = tl.arange(0, 128)
    offset = token * TOKEN_STRIDE + head * HEAD_STRIDE
    value = tl.load(Source + offset[:, None] + col[None, :], active[:, None], other=0).to(tl.float32)
    peak = tl.max(tl.abs(value), axis=1)
    scale = tl.where(peak > 0.0, peak * (1.0 / 127.0), 1.0)
    quantized = _round_and_clamp(value, scale[:, None], 127.0)
    if KEY_MMAC_LAYOUT:
        tl.static_assert(PAGE == 64 and HEADS == 4)
        code = page[:, None] * CODE_PAGE_STRIDE + key_fragment_offset(
            (slot % PAGE)[:, None], head[:, None], col[None, :],
        )
    elif VALUE_MMAC_LAYOUT:
        tl.static_assert(PAGE == 64 and HEADS == 4)
        code = page[:, None] * CODE_PAGE_STRIDE + value_fragment_offset(
            (slot % PAGE)[:, None], head[:, None], col[None, :],
        )
    else:
        code = code_offset[:, None] + col[None, :]
    tl.store(Codes + code, quantized, active[:, None])
    tl.store(Scales + scale_offset, scale, active)


@triton.jit
def _encode_kv(K, V, Slots, KCode, KScale, VCode, VScale,
               TOKENS: tl.constexpr, ROW_TILE: tl.constexpr, CAPACITY: tl.constexpr,
               K_TOKEN: tl.constexpr, K_HEAD: tl.constexpr, V_TOKEN: tl.constexpr, V_HEAD: tl.constexpr,
               K_CODE_PAGE: tl.constexpr, K_SCALE_PAGE: tl.constexpr,
               V_CODE_PAGE: tl.constexpr, V_SCALE_PAGE: tl.constexpr, VALUE_MMAC_LAYOUT: tl.constexpr,
               KEY_MMAC_LAYOUT: tl.constexpr):
    if tl.program_id(1) == 0:
        _encode_rows(K, Slots, KCode, KScale, TOKENS, 4, ROW_TILE,
                     K_TOKEN, K_HEAD, CAPACITY, 64, K_CODE_PAGE, K_SCALE_PAGE, False, KEY_MMAC_LAYOUT)
    else:
        _encode_rows(V, Slots, VCode, VScale, TOKENS, 4, ROW_TILE,
                     V_TOKEN, V_HEAD, CAPACITY, 64, V_CODE_PAGE, V_SCALE_PAGE, VALUE_MMAC_LAYOUT)


def quantize_prefill_query(query, *, row_tile=16, num_warps=4):
    """Return token-major INT8 codes and per-head FP32 scales."""
    _validate_source(query)
    tokens, heads, width = query.shape
    if (heads, width) != (32, 128) or query.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("BW1000 Prefill expects FP16 or BF16 Q with 32 heads of width 128")
    codes = torch.empty(query.shape, device=query.device, dtype=torch.int8)
    scales = torch.empty(query.shape[:2], device=query.device, dtype=torch.float32)
    if tokens:
        _encode_rows[(triton.cdiv(tokens * heads, row_tile),)](
            query, scales, codes, scales, tokens, heads, row_tile, query.stride(0), query.stride(1),
            tokens, 0, 0, 0, num_warps=num_warps, enable_fp_fusion=False,
        )
    return QuantizedRows(codes, scales, width, 8)


def write_prefill_kv(key, value, slots, key_cache, value_cache, *, row_tile=16, num_warps=4,
                     value_mmac_layout=False):
    """Quantize K/V in the physical order used by their subsequent readers."""
    pages, page_size, heads = _validate_cache_write(key, value, slots, key_cache, value_cache)
    if (page_size, heads) != (64, 4) or any(
        cache.width != 128 or cache.bits != 8 or cache.page_head_major or cache.page_transposed
        for cache in (key_cache, value_cache)
    ):
        raise ValueError("BW1000 Prefill expects 64-token slot-major INT8 pages with four 128-wide heads")
    tokens = key.shape[0]
    if tokens:
        _encode_kv[(triton.cdiv(tokens * heads, row_tile), 2)](
            key, value, slots, key_cache.codes, key_cache.scales, value_cache.codes, value_cache.scales,
            tokens, row_tile, pages * page_size, key.stride(0), key.stride(1), value.stride(0), value.stride(1),
            key_cache.codes.stride(0), key_cache.scales.stride(0),
            value_cache.codes.stride(0), value_cache.scales.stride(0), value_mmac_layout,
            isinstance(key_cache, MatrixKeyPages),
            num_warps=num_warps, enable_fp_fusion=False,
        )


def _slot_major_cache(cache: MatrixKeyPages | MatrixValuePages) -> QuantizedRows:
    if cache.codes.shape[1:] != (64, 4, 128) or cache.bits != 8:
        raise ValueError("BW1000 fragments require four 128-wide heads and 64-token INT8 pages")
    storage = torch.empty(cache.codes.shape, dtype=cache.codes.dtype, device=cache.codes.device)
    _restore_page[(storage.shape[0], 16)](
        cache.codes, storage, cache.codes.stride(0), isinstance(cache, MatrixKeyPages), num_warps=4,
    )
    return QuantizedRows(storage, cache.scales, 128, 8, page_strided=True)


def slot_major_keys(key: MatrixKeyPages) -> QuantizedRows:
    """Restore the shared physical format when a shape takes a fallback."""
    return _slot_major_cache(key)


def slot_major_values(value: MatrixValuePages) -> QuantizedRows:
    """Restore the shared physical format when a shape takes a fallback."""
    return _slot_major_cache(value)
