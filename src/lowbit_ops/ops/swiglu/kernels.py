"""Common INT8 SwiGLU arithmetic from the 1b41186 handoff."""

import triton
import triton.language as tl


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
def _swiglu_int8(Preactivation, Codes, Scale, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    value = _swiglu_values(Preactivation + row * WIDTH * 2 + col, valid, WIDTH)
    scale = tl.max(tl.abs(value), axis=0) * (1.0 / 127.0)
    tl.store(Codes + row * WIDTH + col, _swiglu_codes(value, scale), valid)
    tl.store(Scale + row, scale)



def launch_rows(preactivation, codes, scale, *, max_rows=None):
    rows, columns = preactivation.shape
    width = columns // 2
    limit = rows if max_rows is None else max_rows
    for start in range(0, rows, limit):
        stop = min(start + limit, rows)
        _swiglu_int8[(stop - start,)](
            preactivation[start:stop], codes[start:stop], scale[start:stop],
            width, triton.next_power_of_2(width), enable_fp_fusion=False,
        )
