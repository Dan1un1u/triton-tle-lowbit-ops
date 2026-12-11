"""Shared SwiGLU and symmetric INT8 MoE tail."""

from functools import cache
import os

import torch
import triton
import triton.language as tl

from .triton_load import is_kunlun_backend


@triton.jit
def _swiglu_values(base, valid, width: tl.constexpr):
    gate = tl.load(base, valid, other=0).to(tl.float32)
    up = tl.load(base + width, valid, other=0).to(tl.float32)
    return (gate * tl.sigmoid(gate) * up).to(base.dtype.element_ty).to(tl.float32)


@triton.jit
def _swiglu_codes(value, scale):
    ratio = value / tl.where(scale > 0, scale, 1.0)
    return _swiglu_round_codes(ratio)


@triton.jit
def _swiglu_round_codes(ratio):
    ratio = tl.maximum(-127.0, tl.minimum(127.0, ratio))
    # The FP32 addition rounds the bounded ratio to an even integer.
    return ((ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000).to(tl.int8)


@triton.jit
def _swiglu_tile_values(Preactivation, row, col, ROWS: tl.constexpr,
                        ROW_TILE: tl.constexpr, ROW_BOUNDARY: tl.constexpr,
                        BLOCK_IO: tl.constexpr):
    if BLOCK_IO:
        gate_tile = tl.make_block_ptr(Preactivation, (ROWS, 384), (768, 1),
                                      (row, col), (ROW_TILE, 128), (1, 0))
        up_tile = tl.make_block_ptr(Preactivation + 384, (ROWS, 384), (768, 1),
                                    (row, col), (ROW_TILE, 128), (1, 0))
        gate = tl.load(gate_tile, boundary_check=ROW_BOUNDARY, padding_option="zero").to(tl.float32)
        up = tl.load(up_tile, boundary_check=ROW_BOUNDARY, padding_option="zero").to(tl.float32)
    else:
        rows = row + tl.arange(0, ROW_TILE)
        columns = col + tl.arange(0, 128)
        offsets = rows[:, None] * 768 + columns[None, :]
        gate = tl.load(Preactivation + offsets, rows[:, None] < ROWS, 0).to(tl.float32)
        up = tl.load(Preactivation + 384 + offsets, rows[:, None] < ROWS, 0).to(tl.float32)
    reciprocal = 1.0 / (1.0 + tl.exp(-gate))
    return ((gate * up) * reciprocal).to(Preactivation.dtype.element_ty)


@triton.jit
def _store_swiglu_tile(Out, value, row, col, ROWS: tl.constexpr, ROW_TILE: tl.constexpr,
                       ROW_BOUNDARY: tl.constexpr, BLOCK_IO: tl.constexpr):
    if BLOCK_IO:
        output = tl.make_block_ptr(Out, (ROWS, 384), (384, 1), (row, col), (ROW_TILE, 128), (1, 0))
        tl.store(output, value, boundary_check=ROW_BOUNDARY)
    else:
        rows = row + tl.arange(0, ROW_TILE)
        columns = col + tl.arange(0, 128)
        tl.store(Out + rows[:, None] * 384 + columns[None, :], value, rows[:, None] < ROWS)


@triton.jit
def _swiglu_384_tile(Preactivation, Out, Scale, row, ROWS: tl.constexpr,
                     ROW_TILE: tl.constexpr, QUANTIZE: tl.constexpr,
                     HALF_MAX: tl.constexpr, ROW_RECIPROCAL: tl.constexpr, BLOCK_IO: tl.constexpr):
    ROW_BOUNDARY: tl.constexpr = () if ROWS % ROW_TILE == 0 else (0,)
    if QUANTIZE:
        v0 = _swiglu_tile_values(Preactivation, row, 0, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        v1 = _swiglu_tile_values(Preactivation, row, 128, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        v2 = _swiglu_tile_values(Preactivation, row, 256, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        if not HALF_MAX:
            v0 = v0.to(tl.float32)
            v1 = v1.to(tl.float32)
            v2 = v2.to(tl.float32)
        max_abs = tl.maximum(tl.abs(v0), tl.maximum(tl.abs(v1), tl.abs(v2)))
        scale = tl.max(max_abs, axis=1).to(tl.float32) * (1.0 / 127.0)
        if ROW_RECIPROCAL:
            inverse = 1.0 / tl.where(scale > 0.0, scale, 1.0)
            c0 = _swiglu_round_codes(v0.to(tl.float32) * inverse[:, None])
            c1 = _swiglu_round_codes(v1.to(tl.float32) * inverse[:, None])
            c2 = _swiglu_round_codes(v2.to(tl.float32) * inverse[:, None])
        else:
            c0 = _swiglu_codes(v0.to(tl.float32), scale[:, None])
            c1 = _swiglu_codes(v1.to(tl.float32), scale[:, None])
            c2 = _swiglu_codes(v2.to(tl.float32), scale[:, None])
        _store_swiglu_tile(Out, c0, row, 0, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        _store_swiglu_tile(Out, c1, row, 128, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        _store_swiglu_tile(Out, c2, row, 256, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
        rows = row + tl.arange(0, ROW_TILE)
        tl.store(Scale + rows, scale, rows < ROWS)
    else:
        for tile in tl.static_range(0, 3):
            value = _swiglu_tile_values(Preactivation, row, tile * 128, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)
            _store_swiglu_tile(Out, value, row, tile * 128, ROWS, ROW_TILE, ROW_BOUNDARY, BLOCK_IO)


@triton.jit
def _swiglu_384_block(Preactivation, Out, Scale, ROWS: tl.constexpr, ROW_TILE: tl.constexpr,
                     QUANTIZE: tl.constexpr, HALF_MAX: tl.constexpr = False,
                     ROW_RECIPROCAL: tl.constexpr = False, PERSISTENT: tl.constexpr = False,
                     BLOCK_IO: tl.constexpr = True):
    if PERSISTENT:
        for tile in tl.range(tl.program_id(0), tl.cdiv(ROWS, ROW_TILE), tl.num_programs(0), loop_unroll_factor=1):
            _swiglu_384_tile(Preactivation, Out, Scale, tile * ROW_TILE, ROWS,
                            ROW_TILE, QUANTIZE, HALF_MAX, ROW_RECIPROCAL, BLOCK_IO)
    else:
        _swiglu_384_tile(Preactivation, Out, Scale, tl.program_id(0) * ROW_TILE, ROWS,
                        ROW_TILE, QUANTIZE, HALF_MAX, ROW_RECIPROCAL, BLOCK_IO)


@triton.jit
def _swiglu_int8(Preactivation, Codes, Scale, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    value = _swiglu_values(Preactivation + row * WIDTH * 2 + col, valid, WIDTH)
    scale = tl.max(tl.abs(value), axis=0) * (1.0 / 127.0)
    tl.store(Codes + row * WIDTH + col, _swiglu_codes(value, scale), valid)
    tl.store(Scale + row, scale)


@triton.jit
def _swiglu_magnitude_order(value):
    magnitude = value.to(tl.uint32, bitcast=True) & 0x7FFFFFFF
    # The offset puts NaNs below zero in signed order and keeps finite values ordered.
    return (magnitude + 0x007FFFFF).to(tl.int32)


@triton.jit
def _swiglu_768_block(Preactivation, Codes, Scale, ROW_TILE: tl.constexpr):
    rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    cols = tl.arange(0, 256)
    base = Preactivation + rows[:, None] * 1536 + cols[None, :]
    first = _swiglu_values(base, True, 768)
    second = _swiglu_values(base + 256, True, 768)
    third = _swiglu_values(base + 512, True, 768)
    if ROW_TILE == 128:
        first_magnitude = _swiglu_magnitude_order(first)
        second_magnitude = _swiglu_magnitude_order(second)
        third_magnitude = _swiglu_magnitude_order(third)
        magnitudes = tl.maximum(first_magnitude, tl.maximum(second_magnitude, third_magnitude))
        ordered_peak = tl.max(magnitudes, axis=1)
        peak_bits = ordered_peak.to(tl.uint32) - 0x007FFFFF
        peak_bits = tl.where(ordered_peak < 0, 0x7FC00000, peak_bits)
        maximum = peak_bits.to(tl.float32, bitcast=True)
    else:
        max_first = tl.max(tl.abs(first), axis=1)
        max_second = tl.max(tl.abs(second), axis=1)
        max_third = tl.max(tl.abs(third), axis=1)
        maximum = tl.maximum(max_first, tl.maximum(max_second, max_third))
    scale = maximum * (1.0 / 127.0)
    target = Codes + rows[:, None] * 768 + cols[None, :]
    if ROW_TILE == 128:
        inverse = 127.0 / tl.where(maximum > 0.0, maximum, 1.0)
        tl.store(target, _swiglu_round_codes(first * inverse[:, None]))
        tl.store(target + 256, _swiglu_round_codes(second * inverse[:, None]))
        tl.store(target + 512, _swiglu_round_codes(third * inverse[:, None]))
    else:
        tl.store(target, _swiglu_codes(first, scale[:, None]))
        tl.store(target + 256, _swiglu_codes(second, scale[:, None]))
        tl.store(target + 512, _swiglu_codes(third, scale[:, None]))
    tl.store(Scale + rows, scale)


@triton.jit
def _swiglu_p800_pair_values(base):
    gate = tl.load(base)
    up = tl.load(base + 384)
    gate_lo = (gate << 16).to(tl.float32, bitcast=True)
    gate_hi = (gate & 0xFFFF0000).to(tl.float32, bitcast=True)
    up_lo = (up << 16).to(tl.float32, bitcast=True)
    up_hi = (up & 0xFFFF0000).to(tl.float32, bitcast=True)
    lo = (gate_lo * tl.sigmoid(gate_lo) * up_lo).to(tl.bfloat16).to(tl.float32)
    hi = (gate_hi * tl.sigmoid(gate_hi) * up_hi).to(tl.bfloat16).to(tl.float32)
    return lo, hi


@triton.jit
def _swiglu_p800_pair_store(destination, lo, hi, inverse):
    lo = tl.maximum(-127.0, tl.minimum(127.0, lo * inverse[:, None]))
    hi = tl.maximum(-127.0, tl.minimum(127.0, hi * inverse[:, None]))
    lo_bits = (lo + 12582912.0).to(tl.uint32, bitcast=True) - 0x4B400000
    hi_bits = (hi + 12582912.0).to(tl.uint32, bitcast=True) - 0x4B400000
    tl.store(destination, ((lo_bits & 255) | ((hi_bits & 255) << 8)).to(tl.uint16))


@triton.jit
def _swiglu_p800_bf16_pairs(Preactivation, Codes, Scale, ROW_TILE: tl.constexpr):
    rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    cols = tl.arange(0, 128)
    base = Preactivation.to(tl.pointer_type(tl.uint32)) + rows[:, None] * 768 + cols[None, :]
    a_lo, a_hi = _swiglu_p800_pair_values(base)
    b_lo, b_hi = _swiglu_p800_pair_values(base + 128)
    c_lo, c_hi = _swiglu_p800_pair_values(base + 256)

    a = tl.maximum(_swiglu_magnitude_order(a_lo), _swiglu_magnitude_order(a_hi))
    b = tl.maximum(_swiglu_magnitude_order(b_lo), _swiglu_magnitude_order(b_hi))
    c = tl.maximum(_swiglu_magnitude_order(c_lo), _swiglu_magnitude_order(c_hi))
    ordered_peak = tl.max(tl.maximum(a, tl.maximum(b, c)), axis=1)
    peak_bits = tl.where(ordered_peak < 0, 0x7FC00000, ordered_peak.to(tl.uint32) - 0x007FFFFF)
    maximum = peak_bits.to(tl.float32, bitcast=True)
    inverse = 127.0 / tl.where(maximum > 0.0, maximum, 1.0)

    destination = Codes.to(tl.pointer_type(tl.uint16)) + rows[:, None] * 384 + cols[None, :]
    _swiglu_p800_pair_store(destination, a_lo, a_hi, inverse)
    _swiglu_p800_pair_store(destination + 128, b_lo, b_hi, inverse)
    _swiglu_p800_pair_store(destination + 256, c_lo, c_hi, inverse)
    tl.store(Scale + rows, maximum * (1.0 / 127.0))


@triton.jit
def _swiglu_int8_width384(Preactivation, Codes, Scale):
    col = tl.arange(0, 128)
    for step in tl.range(2, num_stages=1, loop_unroll_factor=1):
        row = tl.program_id(0) + step * tl.num_programs(0)
        base = Preactivation + row * 768 + col
        first = _swiglu_values(base, True, 384)
        second = _swiglu_values(base + 128, True, 384)
        third = _swiglu_values(base + 256, True, 384)
        maximum = tl.maximum(tl.abs(first), tl.maximum(tl.abs(second), tl.abs(third)))
        scale = tl.max(maximum, axis=0) * (1.0 / 127.0)
        dest = Codes + row * 384 + col
        tl.store(dest, _swiglu_codes(first, scale))
        tl.store(dest + 128, _swiglu_codes(second, scale))
        tl.store(dest + 256, _swiglu_codes(third, scale))
        tl.store(Scale + row, scale)


@triton.jit
def _swiglu_word_value(gate_word, up_word, shift: tl.constexpr):
    gate = (gate_word >> shift).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    up = (up_word >> shift).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    return (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _swiglu_load_pair(base):
    gate = tl.load(base)
    up = tl.load(base + 192)
    return _swiglu_word_value(gate, up, 0), _swiglu_word_value(gate, up, 16)


@triton.jit
def _swiglu_store_pair(dest, low, high, scale):
    low = _swiglu_codes(low, scale).to(tl.uint8).to(tl.uint16)
    high = _swiglu_codes(high, scale).to(tl.uint8).to(tl.uint16)
    tl.store(dest, (low | (high << 8)).to(tl.uint16), cache_modifier=".cg")


@triton.jit
def _swiglu_int8_width384_warp_rows(Preactivation, Codes, Scale):
    row = tl.program_id(0) * 2 + tl.arange(0, 2)
    lane = tl.arange(0, 64)
    base = Preactivation.to(tl.pointer_type(tl.uint32)) + row[:, None] * 384 + lane[None, :]
    a0, a1 = _swiglu_load_pair(base)
    b0, b1 = _swiglu_load_pair(base + 64)
    c0, c1 = _swiglu_load_pair(base + 128)
    first = tl.maximum(tl.abs(a0), tl.abs(a1))
    second = tl.maximum(tl.abs(b0), tl.abs(b1))
    third = tl.maximum(tl.abs(c0), tl.abs(c1))
    scale = tl.max(tl.maximum(first, tl.maximum(second, third)), axis=1) * (1.0 / 127.0)
    dest = Codes.to(tl.pointer_type(tl.uint16)) + row[:, None] * 192 + lane[None, :]
    _swiglu_store_pair(dest, a0, a1, scale[:, None])
    _swiglu_store_pair(dest + 64, b0, b1, scale[:, None])
    _swiglu_store_pair(dest + 128, c0, c1, scale[:, None])
    # Write each scale from the warp that reduced that row.
    tl.store(Scale + row[:, None] + lane[None, :], scale[:, None], lane[None, :] == 0)


@cache
def _is_t150(device):
    return device.type == "cuda" and torch.cuda.get_device_name(device) == "Iluvatar BI-V150"


def swiglu_int8(preactivation, *, out=None):
    """Round to the input dtype, then return INT8 codes and FP32 row scales."""
    if (preactivation.ndim != 2 or preactivation.dtype not in (torch.float16, torch.bfloat16)
            or not preactivation.is_contiguous()):
        raise ValueError("SwiGLU expects contiguous FP16/BF16 [M,2H]")
    rows, columns = preactivation.shape
    if columns == 0 or columns % 2:
        raise ValueError("SwiGLU requires two equal nonempty halves")
    width = columns // 2
    device = preactivation.device
    if out is None:
        codes = torch.empty((rows, width), device=device, dtype=torch.int8)
        scale = torch.empty(rows, device=device, dtype=torch.float32)
    else:
        codes, scale = out
        if (codes.shape != (rows, width) or codes.dtype != torch.int8
                or scale.shape != (rows,) or scale.dtype != torch.float32
                or codes.device != device or scale.device != device
                or not codes.is_contiguous() or not scale.is_contiguous()):
            raise ValueError("out must contain contiguous INT8 [M,H] and FP32 [M] on the same device")
    if rows == 65536 and width == 384 and preactivation.dtype == torch.bfloat16 and _is_t150(device):
        if preactivation.data_ptr() % 4 == 0 and codes.data_ptr() % 2 == 0:
            _swiglu_int8_width384_warp_rows[(rows // 2,)](
                preactivation, codes, scale, num_warps=2, enable_fp_fusion=False,
            )
        else:
            _swiglu_int8_width384[(rows // 2,)](
                preactivation, codes, scale, num_warps=1, enable_fp_fusion=False,
            )
    elif (device.type == "cuda" and width == 768 and rows >= 32768 and rows % 32 == 0
          and is_kunlun_backend()):
        kernel = _swiglu_768_block
        row_tile = 32
        if (rows % 128 == 0 and preactivation.dtype == torch.bfloat16
                and os.environ.get("FLAGOS_P800_SWIGLU_TILE") == "128"):
            row_tile = 128
            if preactivation.data_ptr() % 4 == 0 and codes.data_ptr() % 2 == 0:
                kernel = _swiglu_p800_bf16_pairs
                row_tile = 64
        kernel[(rows // row_tile,)](preactivation, codes, scale, row_tile, enable_fp_fusion=False)
    elif (device.type == "npu" and width == 384 and rows >= 1024
          and preactivation.data_ptr() % 32 == codes.data_ptr() % 32 == scale.data_ptr() % 32 == 0):
        row_tile = 32
        rows_per_launch = row_tile * 65535
        for start in range(0, rows, rows_per_launch):
            stop = min(start + rows_per_launch, rows)
            span = stop - start
            blocks = triton.cdiv(span, row_tile)
            persistent = span >= 262144 and span % row_tile == 0
            _swiglu_384_block[(min(blocks, 48) if persistent else blocks,)](
                preactivation[start:stop], codes[start:stop], scale[start:stop],
                span, row_tile, True, True, persistent, persistent, num_warps=4, num_stages=1,
                enable_fp_fusion=False, multibuffer=False,
            )
    elif rows:
        rows_per_launch = 65535 if device.type == "npu" else rows
        for start in range(0, rows, rows_per_launch):
            stop = min(start + rows_per_launch, rows)
            _swiglu_int8[(stop - start,)](
                preactivation[start:stop], codes[start:stop], scale[start:stop],
                width, triton.next_power_of_2(width), enable_fp_fusion=False,
            )
    return codes, scale
