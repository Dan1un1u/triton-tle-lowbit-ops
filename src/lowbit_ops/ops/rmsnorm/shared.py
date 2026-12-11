"""Triton RMSNorm kernels shared by the GPU and NPU dispatchers."""

import triton
import triton.language as tl


@triton.jit
def _rmsnorm(X, Residual, Gamma, Codes, Scale, NextResidual, Normalized,
             WIDTH: tl.constexpr, EPS: tl.constexpr, ADD_RESIDUAL: tl.constexpr,
             QUANTIZE: tl.constexpr, OUTPUT_NORMALIZED: tl.constexpr, PACK_CODES: tl.constexpr = False):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    index = row * WIDTH + col
    total = tl.load(X + index).to(tl.float32)
    if ADD_RESIDUAL:
        total = total + tl.load(Residual + index).to(tl.float32)
        tl.store(NextResidual + index, total.to(tl.bfloat16))
    rho = tl.rsqrt(tl.sum(total * total, axis=0) * (1.0 / WIDTH) + EPS)
    # Round the unit vector and the weighted output to BF16.
    unit = (total * rho).to(tl.bfloat16).to(tl.float32)
    gamma = tl.load(Gamma + col).to(tl.float32)
    value_bf16 = (unit * gamma).to(tl.bfloat16)
    normalized = value_bf16.to(tl.float32)
    if OUTPUT_NORMALIZED:
        tl.store(Normalized + index, value_bf16)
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
    active = rows[:, None] < ROWS
    base = (rows // HEADS) * TOKEN_STRIDE + (rows % HEADS) * HEAD_STRIDE
    value = tl.load(x + base[:, None] + cols[None, :], active, 0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(value * value, axis=1) * (1.0 / 128.0) + EPS)
    unit = (value * inv_rms[:, None]).to(tl.bfloat16).to(tl.float32)
    weight = tl.load(gamma + cols).to(tl.float32)
    tl.store(output + rows[:, None] * 128 + cols[None, :], unit * weight[None, :], active)
