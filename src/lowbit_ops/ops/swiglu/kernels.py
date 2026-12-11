"""Shared arithmetic for floating SwiGLU and symmetric INT8 quantization."""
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
