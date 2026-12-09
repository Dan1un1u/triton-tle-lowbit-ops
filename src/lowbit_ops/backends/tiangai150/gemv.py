import torch
import triton
import triton.language as tl


@triton.jit
def _corex_dot4(weights, activation):
    return tl.inline_asm_elementwise(
        "ml_dot4_add_i32_i8 $0, $1, $2, 0",
        constraints="=r,r,r", args=[weights, activation], dtype=tl.int32, is_pure=True, pack=1,
    )


@triton.jit
def _scaled_int8_gemv_dot4(a_ptr, w_ptr, sa_ptr, sw_ptr, output_ptr, k: tl.constexpr, block_n: tl.constexpr):
    cols = tl.program_id(0) * block_n + tl.arange(0, block_n)
    words = tl.arange(0, k // 4)
    a = tl.load(a_ptr.to(tl.pointer_type(tl.int32)) + words)
    w = tl.load(w_ptr.to(tl.pointer_type(tl.int32)) + cols[:, None] * (k // 4) + words[None, :])
    partials = _corex_dot4(w, a[None, :])
    product = tl.sum(partials, axis=1).to(tl.float32)
    row_scale = tl.load(sa_ptr).to(tl.float32)
    channel_scale = tl.load(sw_ptr + cols).to(tl.float32)
    tl.store(output_ptr + cols, product * row_scale * channel_scale)
