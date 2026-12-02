"""Fused FP16 SwiGLU and symmetric per-token INT8 quantization for the MoE tail."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fp16_activation(inputs, offset, valid, COL_START: tl.constexpr):
    gate = tl.load(inputs + offset + COL_START, valid, 0).to(tl.float32)
    up = tl.load(inputs + offset + COL_START + 384, valid, 0).to(tl.float32)
    return (gate * tl.sigmoid(gate) * up).to(tl.float16).to(tl.float32)


@triton.jit
def _encode(value, divisor):
    ratio = value / divisor[:, None]
    # Over [-127, 127], a FP32 addition at exponent 23 rounds to the nearest even integer.
    rounded = (ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000
    return rounded.to(tl.int8)


@triton.jit
def _compute_tile(inputs, codes, scales, tile, ROWS: tl.constexpr, TILE_ROWS: tl.constexpr,
                  STRIPES: tl.constexpr):
    row = tile * TILE_ROWS + tl.arange(0, TILE_ROWS)
    if STRIPES:
        col = tl.arange(0, 128)
        address = row[:, None] * 768 + col[None, :]
        valid = row[:, None] < ROWS
        first = _fp16_activation(inputs, address, valid, 0)
        middle = _fp16_activation(inputs, address, valid, 128)
        last = _fp16_activation(inputs, address, valid, 256)
        max_abs = tl.maximum(tl.maximum(tl.abs(first), tl.abs(middle)), tl.abs(last))
        scale = tl.max(max_abs, axis=1) * (1.0 / 127.0)
        divisor = tl.where(scale > 0, scale, 1)
        output = row[:, None] * 384 + col[None, :]
        tl.store(codes + output, _encode(first, divisor), valid)
        tl.store(codes + output + 128, _encode(middle, divisor), valid)
        tl.store(codes + output + 256, _encode(last, divisor), valid)
    else:
        col = tl.arange(0, 512)
        valid = (row[:, None] < ROWS) & (col[None, :] < 384)
        activation = _fp16_activation(inputs, row[:, None] * 768 + col[None, :], valid, 0)
        scale = tl.max(tl.abs(activation), axis=1) * (1.0 / 127.0)
        result = _encode(activation, tl.where(scale > 0, scale, 1))
        tl.store(codes + row[:, None] * 384 + col[None, :], result, valid)
    tl.store(scales + row, scale, row < ROWS)


@triton.jit
def _swiglu_quant(inputs, codes, scales, ROWS: tl.constexpr, TILE_ROWS: tl.constexpr, CORES: tl.constexpr,
                  STRIPES: tl.constexpr):
    if CORES == 0:
        _compute_tile(inputs, codes, scales, tl.program_id(0), ROWS, TILE_ROWS, STRIPES)
    else:
        tiles: tl.constexpr = triton.cdiv(ROWS, TILE_ROWS)
        for tile in range(tl.program_id(0), tiles, CORES):
            _compute_tile(inputs, codes, scales, tile, ROWS, TILE_ROWS, STRIPES)


def swiglu_fp16_quant(x, tile_rows=8, cores=0, stripes=False):
    if x.ndim != 2 or x.shape[1] != 768 or x.dtype != torch.float16 or not x.is_contiguous():
        raise ValueError("SwiGLU expects contiguous FP16 input with 768 columns")
    rows = x.shape[0]
    q = torch.empty((rows, 384), device=x.device, dtype=torch.int8)
    scale = torch.empty(rows, device=x.device, dtype=torch.float32)
    if rows:
        _swiglu_quant[(cores or triton.cdiv(rows, tile_rows),)](
            x, q, scale, rows, tile_rows, cores, stripes, num_warps=4, multibuffer=False)
    return q, scale
