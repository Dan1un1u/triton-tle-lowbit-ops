"""Shared FP16/BF16 row operators with optional symmetric INT8 output."""
import triton
import triton.language as tl


@triton.jit
def _write(value, Out, Scales, offset, row, valid, valid_row,
           QUANT: tl.constexpr, AXIS: tl.constexpr):
    if QUANT:
        scale = tl.max(tl.abs(value), axis=AXIS) * (1.0 / 127.0)
        divisor = tl.where(scale > 0.0, scale, 1.0)
        if AXIS == 1:
            divisor = divisor[:, None]
        ratio = tl.maximum(-127.0, tl.minimum(127.0, value / divisor))
        # Round bounded FP32 values to nearest even before narrowing.
        code = (ratio + 12582912.0).to(tl.int32, bitcast=True) - 0x4B400000
        tl.store(Out + offset, code.to(tl.int8), valid)
        tl.store(Scales + row, scale, valid_row)
    else:
        tl.store(Out + offset, value, valid)


@triton.jit
def _rms_values(value, gamma, WIDTH: tl.constexpr, EPS: tl.constexpr,
                DTYPE: tl.constexpr, AXIS: tl.constexpr):
    inv = tl.rsqrt(tl.sum(value * value, axis=AXIS) * (1.0 / WIDTH) + EPS)
    if AXIS == 1:
        inv = inv[:, None]
    unit = (value * inv).to(DTYPE).to(tl.float32)
    return (unit * gamma).to(DTYPE).to(tl.float32)


@triton.jit
def _swiglu_values(base, valid, WIDTH: tl.constexpr):
    gate = tl.load(base, valid, 0).to(tl.float32)
    up = tl.load(base + WIDTH, valid, 0).to(tl.float32)
    return (gate * tl.sigmoid(gate) * up).to(base.dtype.element_ty).to(tl.float32)


@triton.jit
def encode_rows(X, Out, Scales, N: tl.constexpr, WIDTH: tl.constexpr, R: tl.constexpr,
                C: tl.constexpr, SERIAL: tl.constexpr = False):
    columns = tl.arange(0, C)
    if SERIAL:
        for step in range(R):
            row = tl.program_id(0) + step * tl.num_programs(0)
            valid = (row < N) & (columns < WIDTH)
            offset = row * WIDTH + columns
            value = tl.load(X + offset, valid, 0).to(tl.float32)
            _write(value, Out, Scales, offset, row, valid, row < N, True, 0)
    else:
        rows = tl.program_id(0) * R + tl.arange(0, R)
        valid = (rows[:, None] < N) & (columns[None, :] < WIDTH)
        offset = rows[:, None] * WIDTH + columns[None, :]
        value = tl.load(X + offset, valid, 0).to(tl.float32)
        _write(value, Out, Scales, offset, rows, valid, rows < N, True, 1)


@triton.jit
def rmsnorm_rows(X, Gamma, Out, Scales, N: tl.constexpr, WIDTH: tl.constexpr,
                 R: tl.constexpr, EPS: tl.constexpr, QUANT: tl.constexpr,
                 SERIAL: tl.constexpr = False):
    columns = tl.arange(0, WIDTH)
    gamma = tl.load(Gamma + columns).to(tl.float32)
    # Keep a single row of live intermediates when local storage is limited.
    if SERIAL:
        for step in range(R):
            row = tl.program_id(0) + step * tl.num_programs(0)
            offset = row * WIDTH + columns
            value = tl.load(X + offset, row < N, 0).to(tl.float32)
            normalized = _rms_values(value, gamma, WIDTH, EPS, X.dtype.element_ty, 0)
            _write(normalized, Out, Scales, offset, row, row < N, row < N, QUANT, 0)
    else:
        rows = tl.program_id(0) * R + tl.arange(0, R)
        offset = rows[:, None] * WIDTH + columns[None, :]
        value = tl.load(X + offset, rows[:, None] < N, 0).to(tl.float32)
        normalized = _rms_values(value, gamma[None, :], WIDTH, EPS, X.dtype.element_ty, 1)
        _write(normalized, Out, Scales, offset, rows, rows[:, None] < N, rows < N, QUANT, 1)


@triton.jit
def swiglu_rows(X, Out, Scales, N: tl.constexpr, WIDTH: tl.constexpr,
                R: tl.constexpr, C: tl.constexpr, QUANT: tl.constexpr,
                SERIAL: tl.constexpr = False):
    columns = tl.arange(0, C)
    if SERIAL:
        for step in range(R):
            row = tl.program_id(0) + step * tl.num_programs(0)
            valid = (row < N) & (columns < WIDTH)
            value = _swiglu_values(X + row * (2 * WIDTH) + columns, valid, WIDTH)
            _write(value, Out, Scales, row * WIDTH + columns, row, valid, row < N, QUANT, 0)
    else:
        rows = tl.program_id(0) * R + tl.arange(0, R)
        valid = (rows[:, None] < N) & (columns[None, :] < WIDTH)
        value = _swiglu_values(X + rows[:, None] * (2 * WIDTH) + columns[None, :], valid, WIDTH)
        _write(value, Out, Scales, rows[:, None] * WIDTH + columns[None, :],
               rows, valid, rows < N, QUANT, 1)
