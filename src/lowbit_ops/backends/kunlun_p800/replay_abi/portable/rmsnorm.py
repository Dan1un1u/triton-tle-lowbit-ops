"""Qwen3-30B prefill residual RMSNorm and symmetric per-token INT8 quantization."""

import torch
import triton
import triton.language as tl

from .triton_load import is_kunlun_backend


@triton.jit
def _bf16_rne_bits(value):
    bits = value.to(tl.uint32, bitcast=True)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    # Preserve NaNs while making the rounding independent of backend truncation.
    return tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC00000, rounded)


@triton.jit
def _unpack_bf16_word(word):
    return (word << 16).to(tl.float32, bitcast=True), (word & 0xFFFF0000).to(tl.float32, bitcast=True)


@triton.jit
def _norm_pack_word(low, high):
    return (_bf16_rne_bits(low) >> 16) | _bf16_rne_bits(high)


@triton.jit
def _norm_int8_byte(value, inv):
    ratio = tl.maximum(-127.0, tl.minimum(127.0, value * inv[:, None]))
    return ((ratio + 12582912.0).to(tl.uint32, bitcast=True) - 0x4B400000) & 0xFF


@triton.jit
def _rmsnorm_hidden_packed(x, res, weight, normed, residual,
                           TOTAL_ROWS: tl.constexpr, ROW_TILE: tl.constexpr, EPS: tl.constexpr):
    start = tl.program_id(0) * ROW_TILE
    shape: tl.constexpr = (TOTAL_ROWS, 1024)
    strides: tl.constexpr = (1024, 1)
    offsets = (start, 0)
    block: tl.constexpr = (ROW_TILE, 1024)
    order: tl.constexpr = (1, 0)
    x = x.to(tl.pointer_type(tl.uint32))
    res = res.to(tl.pointer_type(tl.uint32))
    xlo, xhi = _unpack_bf16_word(tl.load(tl.make_block_ptr(x, shape, strides, offsets, block, order)))
    rlo, rhi = _unpack_bf16_word(tl.load(tl.make_block_ptr(res, shape, strides, offsets, block, order)))
    lo, hi = xlo + rlo, xhi + rhi
    variance = tl.sum(lo * lo + hi * hi, 1) * (1.0 / 2048.0) + EPS
    inv_rms = tl.rsqrt(variance)[:, None]
    weight = weight.to(tl.pointer_type(tl.uint32))
    g_lo, g_hi = _unpack_bf16_word(tl.load(weight + tl.arange(0, 1024)))
    unit_lo = _bf16_rne_bits(lo * inv_rms).to(tl.float32, bitcast=True)
    unit_hi = _bf16_rne_bits(hi * inv_rms).to(tl.float32, bitcast=True)
    normalized = _norm_pack_word(unit_lo * g_lo[None, :], unit_hi * g_hi[None, :])
    normed = normed.to(tl.pointer_type(tl.uint32))
    residual = residual.to(tl.pointer_type(tl.uint32))
    tl.store(tl.make_block_ptr(normed, shape, strides, offsets, block, order), normalized)
    tl.store(tl.make_block_ptr(residual, shape, strides, offsets, block, order), _norm_pack_word(lo, hi))


@triton.jit
def _quantize_packed_norm(normed, codes, scale, TOTAL_ROWS: tl.constexpr, ROW_TILE: tl.constexpr):
    start = tl.program_id(0) * ROW_TILE
    shape: tl.constexpr = (TOTAL_ROWS, 1024)
    strides: tl.constexpr = (1024, 1)
    block: tl.constexpr = (ROW_TILE, 1024)
    n = tl.load(tl.make_block_ptr(normed.to(tl.pointer_type(tl.uint32)), shape, strides,
                                   (start, 0), block, (1, 0)))
    lo, hi = _unpack_bf16_word(n)
    # Clearing the sign bit preserves the magnitude order of finite BF16 values.
    magnitude = n & 0x7FFF7FFF
    low_bits = (magnitude & 0xFFFF).to(tl.int32)
    high_bits = (magnitude >> 16).to(tl.int32)
    peak_bits = tl.max(tl.maximum(low_bits, high_bits), axis=1)
    peak = (peak_bits << 16).to(tl.float32, bitcast=True)
    inv = 127.0 / tl.where(peak > 0.0, peak, 1.0)
    q = (_norm_int8_byte(lo, inv) | (_norm_int8_byte(hi, inv) << 8)).to(tl.uint16)
    dst = tl.make_block_ptr(codes.to(tl.pointer_type(tl.uint16)), shape, strides, (start, 0), block, (1, 0))
    tl.store(dst, q)
    tl.store(scale + start + tl.arange(0, ROW_TILE), peak * (1.0 / 127.0))


@triton.jit
def _round_bf16_for_rms(value, EXPLICIT_RNE: tl.constexpr):
    if EXPLICIT_RNE:
        return _bf16_rne_bits(value).to(tl.float32, bitcast=True)
    return value.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rmsnorm(X, Residual, Gamma, Codes, Scale, NextResidual, Normalized,
             WIDTH: tl.constexpr, EPS: tl.constexpr, ADD_RESIDUAL: tl.constexpr,
             QUANTIZE: tl.constexpr, OUTPUT_NORMALIZED: tl.constexpr, PACK_CODES: tl.constexpr = False,
             EXPLICIT_RNE: tl.constexpr = False):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    index = row * WIDTH + col
    total = tl.load(X + index).to(tl.float32)
    if ADD_RESIDUAL:
        total = total + tl.load(Residual + index).to(tl.float32)
        tl.store(NextResidual + index, total.to(tl.bfloat16))
    rho = tl.rsqrt(tl.sum(total * total, axis=0) * (1.0 / WIDTH) + EPS)
    # Round the unit vector and the weighted output to BF16.
    unit = _round_bf16_for_rms(total * rho, EXPLICIT_RNE)
    gamma = tl.load(Gamma + col).to(tl.float32)
    normalized = _round_bf16_for_rms(unit * gamma, EXPLICIT_RNE)
    if OUTPUT_NORMALIZED:
        tl.store(Normalized + index, normalized.to(tl.bfloat16))
    if QUANTIZE:
        maximum = tl.max(tl.abs(normalized), axis=0)
        ratio = normalized * (127.0 / tl.where(maximum > 0.0, maximum, 1.0))
        ratio = tl.maximum(-127.0, tl.minimum(127.0, ratio))
        # The offset addition rounds the bounded FP32 ratio to the nearest even integer.
        code = ((ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000).to(tl.int8)
        if PACK_CODES:
            low, high = tl.split(tl.reshape(code.to(tl.uint8, bitcast=True), (WIDTH // 2, 2)))
            packed = low.to(tl.uint16) | (high.to(tl.uint16) << 8)
            pairs = row * (WIDTH // 2) + tl.arange(0, WIDTH // 2)
            tl.store(Codes.to(tl.pointer_type(tl.uint16)) + pairs, packed)
        else:
            tl.store(Codes + index, code)
        tl.store(Scale + row, maximum * (1.0 / 127.0))


@triton.jit
def _rmsnorm_heads(x, gamma, output, HEADS: tl.constexpr, TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
                   ROWS: tl.constexpr, ROW_TILE: tl.constexpr, EPS: tl.constexpr):
    rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    cols = tl.arange(0, 128)
    active = rows[:, None] < ROWS if ROWS % ROW_TILE else None
    base = (rows // HEADS) * TOKEN_STRIDE + (rows % HEADS) * HEAD_STRIDE
    value = tl.load(x + base[:, None] + cols[None, :], active,
                    0.0 if ROWS % ROW_TILE else None).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(value * value, axis=1) * (1.0 / 128.0) + EPS)
    unit = (value * inv_rms[:, None]).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(gamma + cols).to(tl.float32)
    tl.store(output + rows[:, None] * 128 + cols[None, :], unit * weight[None, :], active)


def rmsnorm_heads_bf16(x, gamma, eps, *, row_tile=8):
    """Normalize BF16 query or key heads directly from a projection view."""
    if (x.ndim != 3 or x.shape[-1] != 128 or x.stride(-1) != 1 or x.dtype != torch.bfloat16
            or gamma.shape != (128,) or gamma.device != x.device or gamma.dtype != x.dtype):
        raise ValueError("expected BF16 [tokens,heads,128] with a contiguous last dimension and matching weights")
    rows = x.numel() // 128
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        _rmsnorm_heads[(triton.cdiv(rows, row_tile),)](
            x, gamma.contiguous(), out, x.size(1), x.stride(0), x.stride(1), rows, row_tile, eps,
            num_warps=4, enable_fp_fusion=False,
        )
    return out


def qwen3_rmsnorm_quant(x, residual, gamma, *, out=None):
    """Return INT8 codes, FP32 token scales and the updated BF16 residual."""
    if x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("x must be contiguous BF16 [M,2048]")
    rows, width = x.shape
    for tensor, shape in ((residual, x.shape), (gamma, (width,))):
        if (tensor.shape != shape or tensor.dtype != x.dtype or tensor.device != x.device
                or not tensor.is_contiguous()):
            raise ValueError("residual and gamma must match the Qwen3 BF16 layout and device")

    spec = ((x.shape, torch.int8), ((rows,), torch.float32), (x.shape, x.dtype))
    if out is None:
        out = tuple(torch.empty(shape, dtype=dtype, device=x.device) for shape, dtype in spec)
    elif len(out) != len(spec) or any(
        tensor.shape != shape or tensor.dtype != dtype or tensor.device != x.device or not tensor.is_contiguous()
        for tensor, (shape, dtype) in zip(out, spec)
    ):
        raise ValueError("out must be contiguous INT8 [M,2048], FP32 [M] and BF16 [M,2048] on the input device")
    if rows:
        explicit_rne = x.device.type == "cuda" and is_kunlun_backend()
        _rmsnorm[(rows,)](x, residual, gamma, *out, None, width, 1e-6, True, True, False,
                          EXPLICIT_RNE=explicit_rne, num_warps=4, enable_fp_fusion=False)
    return out


def rmsnorm_bf16(x, gamma, eps, *, residual=None, quantize=False, pack_codes=False, num_warps=4):
    """Return BF16 normalized data, residual and optional per-row INT8 data."""
    width = x.shape[-1]
    if x.dtype != torch.bfloat16 or width not in (128, 2048) or gamma.shape != (width,) or gamma.dtype != x.dtype:
        raise ValueError("RMSNorm expects BF16 inputs with a Qwen3 head or hidden width")
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype):
        raise ValueError("the RMSNorm residual must have the same shape and dtype")
    rows = x.numel() // width
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    next_residual = torch.empty_like(out) if residual is not None else None
    codes = torch.empty((rows, width), device=x.device, dtype=torch.int8) if quantize else None
    scales = torch.empty(rows, device=x.device, dtype=torch.float32) if quantize else None
    kunlun_quant = quantize and x.device.type == "cuda" and is_kunlun_backend()
    if (kunlun_quant and width == 2048 and rows == 8192 and residual is not None and not pack_codes
            and x.is_contiguous() and residual.is_contiguous() and gamma.is_contiguous()
            and x.data_ptr() % 4 == residual.data_ptr() % 4 == gamma.data_ptr() % 4 == 0):
        row_tile = 16
        grid = (rows // row_tile,)
        _rmsnorm_hidden_packed[grid](
            x, residual, gamma, out, next_residual, rows, row_tile, eps,
            enable_fp_fusion=False, per_op_decision=False,
        )
        _quantize_packed_norm[grid](
            out, codes, scales, rows, row_tile, enable_fp_fusion=False, per_op_decision=False,
        )
    elif rows:
        _rmsnorm[(rows,)](x.contiguous(), residual.contiguous() if residual is not None else None,
                          gamma.contiguous(), codes, scales, next_residual, out,
                          width, eps, residual is not None, quantize, True, pack_codes,
                          EXPLICIT_RNE=kunlun_quant, num_warps=num_warps, enable_fp_fusion=False)
    return out, next_residual, (codes, scales) if quantize else None
