"""NPU kernels for row-quantized SwiGLU."""

import triton
import triton.language as tl

from .kernels import _swiglu_codes, _swiglu_values


@triton.jit
def _swiglu_int8(Preactivation, Codes, Scale, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    valid = col < WIDTH
    value = _swiglu_values(Preactivation + row * WIDTH * 2 + col, valid, WIDTH)
    scale = tl.max(tl.abs(value), axis=0) * (1.0 / 127.0)
    tl.store(Codes + row * WIDTH + col, _swiglu_codes(value, scale), valid)
    tl.store(Scale + row, scale)


def launch_rows(preactivation, codes, scale):
    rows, columns = preactivation.shape
    width = columns // 2
    # The Ascend runtime accepts at most 65,535 programs per launch.
    limit = 65_535
    for start in range(0, rows, limit):
        stop = min(start + limit, rows)
        _swiglu_int8[(stop - start,)](
            preactivation[start:stop], codes[start:stop], scale[start:stop],
            width, triton.next_power_of_2(width), enable_fp_fusion=False,
        )
