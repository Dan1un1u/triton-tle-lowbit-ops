"""Standalone SwiGLU on [G0,G1,U0,U1]. Preserve two independent BF16 roundings.

One warp owns a complete 384-channel scale domain. The INT8 destination is
the original stride for the next two GEMM operands, no post-transpose.
"""

import torch
import triton
import triton.language as tl
from mlp_kernels import _two_bf16
from aligned_bench import _act
from portable.swiglu import _swiglu_store_pair


@triton.jit
def _half_pair(ptr):
    x, y = _two_bf16(ptr)
    u, v = _two_bf16(ptr + 384)
    return _act(x, u, 2), _act(y, v, 2)


@triton.jit
def _run(
    G,
    Q,
    S,
    R: tl.constexpr,
    P: tl.constexpr,
    SHUFFLE: tl.constexpr,
    SINGLE: tl.constexpr,
):
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, 64)
    if SHUFFLE == 0:
        row = r % 32768
        part = r // 32768
    elif SHUFFLE == 1:
        row = (r // (P * 2)) * P + r % P
        part = (r // P) % 2
    elif SHUFFLE == 2:
        row = ((r % 32768) * 3) % 32768
        part = r // 32768
    else:
        row = (r // 2) % 32768
        part = r % 2
    ix = row + part * 32768
    ptr = (
        G.to(tl.pointer_type(tl.uint32))
        + (row * 768 + part * 192)[:, None]
        + c[None, :]
    )
    a, b = _half_pair(ptr)
    d, e = _half_pair(ptr + 64)
    f, g = _half_pair(ptr + 128)
    h = tl.maximum(tl.maximum(tl.abs(a), tl.abs(b)), tl.maximum(tl.abs(d), tl.abs(e)))
    peak = tl.max(tl.maximum(h, tl.maximum(tl.abs(f), tl.abs(g))), 1) * (1.0 / 127.0)
    dest = Q.to(tl.pointer_type(tl.uint16)) + ix[:, None] * 192 + c[None, :]
    _swiglu_store_pair(dest, a, b, peak[:, None])
    _swiglu_store_pair(dest + 64, d, e, peak[:, None])
    _swiglu_store_pair(dest + 128, f, g, peak[:, None])
    if SINGLE:
        tl.store(S + ix[:, None] + c[None, :], peak[:, None], c[None, :] == 0)
    else:
        tl.store(S + ix, peak)


def run(g, spec, info=None):
    r, p, shuffle, mask, warps = spec
    assert g.shape == (32768, 1536) and g.is_contiguous() and g.dtype == torch.bfloat16
    assert r in (1, 2, 4, 8, 16) and p > 0 and p & (p - 1) == 0 and p <= 32768
    q = torch.empty((65536, 384), device=g.device, dtype=torch.int8)
    s = torch.empty(65536, device=g.device, dtype=torch.float32)
    op = _run[(65536 // r,)](
        g, q, s, r, p, shuffle, mask, num_warps=warps, enable_fp_fusion=False
    )
    if info is not None:
        info.update(reg=op.n_regs, smem=op.metadata.shared, spills=op.n_spills)
    return q, s


def swiglu(g):
    """BF16 [32768,1536] -> INT8 [2,32768,384] and FP32 scales [2,32768], flattened."""
    return run(g, (2, 1, 3, 1, 2))
