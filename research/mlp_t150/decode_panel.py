"""Offline weight panels for eight-expert GEMV. Alternate row-major without changing CTA shape."""

import triton
import triton.language as tl
import torch
from decode_kernels import _dot4_add


def pack(w, cols, words):
    e, n, k = w.shape
    return (
        w.view(e, n // cols, cols, k // (words * 4), words * 4)
        .transpose(2, 3)
        .contiguous()
        .view_as(w)
    )


@triton.jit
def _panels(
    x,
    w,
    s,
    sw,
    ids,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
    G: tl.constexpr,
    CHAIN: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid // G % 8
    b = pid // (8 * G) * G + pid % G
    row = 0 if K == 2048 else r
    eid = tl.load(ids + r).to(tl.int32)
    active = (eid >= 0) & (eid < 128)
    e = tl.where(active, eid, 0)
    c = tl.arange(0, B)
    k = tl.arange(0, L)
    wp = w.to(tl.pointer_type(tl.int32)) + (e * N + b * B) * (K // 4)
    xp = x.to(tl.pointer_type(tl.int32)) + row * (K // 4)
    vec = tl.full((B, L), 0, tl.int32)
    for j in tl.static_range(K // (4 * L)):
        v = tl.load(xp + j * L + k)
        if P:
            z = tl.load(wp + j * (B * L) + c[:, None] * L + k[None, :])
        else:
            z = tl.load(wp + j * L + c[:, None] * (K // 4) + k[None, :])
        if CHAIN:
            vec = _dot4_add(z, v[None, :], vec)
        else:
            vec += _dot4_add(z, v[None, :], tl.full((B, L), 0, tl.int32))
    a = tl.load(s + row).to(tl.float32)
    scale = tl.load(sw + e * N + b * B + c).to(tl.float32)
    result = tl.sum(vec, 1).to(tl.float32) * a * scale
    tl.store(out + r * N + b * B + c, tl.where(active, result, 0.0))


def apply(xs, packed, cfg, resources=None):
    x, w, s, sw, ids = xs
    _, n, k = w.shape
    b, words, warps, g, ch = cfg
    assert n % (g * b) == 0 and k % (4 * words) == 0
    out = torch.empty((8, n), device=x.device, dtype=torch.bfloat16)
    obj = _panels[(8 * n // b,)](
        x,
        packed if packed is not None else w,
        s,
        sw,
        ids,
        out,
        n,
        k,
        b,
        words,
        packed is not None,
        g,
        ch,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    if resources is not None:
        resources.update(
            regs=obj.n_regs, spills=obj.n_spills, shared=obj.metadata.shared
        )
    return out
