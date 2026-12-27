"""Hold Down values in registers until all eight route weights have been applied."""

import torch
import triton
import triton.language as tl
from decode_kernels import _dot4_add


@triton.jit
def _dot_reduce(
    x,
    w,
    s,
    sw,
    ids,
    probs,
    output,
    BN: tl.constexpr,
    WORDS: tl.constexpr,
    ORDERED: tl.constexpr,
):
    r = tl.arange(0, 8)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    e = tl.load(ids + r).to(tl.int32)
    valid = (e >= 0) & (e < 128)
    owner = tl.where(valid, e, 0)
    offsets = owner[:, None] * 2048 + n[None, :]
    k = tl.arange(0, WORDS)
    W = w.to(tl.pointer_type(tl.int32)) + offsets[:, :, None] * 96 + k[None, None, :]
    A = x.to(tl.pointer_type(tl.int32)) + r[:, None] * 96 + k[None, :]
    acc = tl.full((8, BN, WORDS), 0, tl.int32)
    for j in tl.static_range(96 // WORDS):
        a = tl.load(A + j * WORDS)
        c = tl.load(W + j * WORDS)
        acc = _dot4_add(c, a[:, None, :], acc)
    scales = tl.load(s + r)
    channels = tl.load(sw + offsets)
    z = (
        (tl.sum(acc, axis=2).to(tl.float32) * scales[:, None] * channels)
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    h = tl.where(valid[:, None], z, 0.0)
    p = tl.load(probs + r)
    vals = h * p[:, None]
    if ORDERED:
        t = tl.trans(vals)
        e0, e1 = tl.split(tl.reshape(t, (BN, 4, 2)))
        b0, b2 = tl.split(tl.reshape(e0, (BN, 2, 2)))
        b1, b3 = tl.split(tl.reshape(e1, (BN, 2, 2)))
        a0, a4 = tl.split(b0)
        a1, a5 = tl.split(b1)
        a2, a6 = tl.split(b2)
        a3, a7 = tl.split(b3)
        value = ((((((a0 + a1) + a2) + a3) + a4) + a5) + a6) + a7
    else:
        value = tl.sum(vals, 0)
    tl.store(output + n, value)


def apply(x, w, s, sw, ids, p, bn, words, warps, ordered=True):
    out = torch.empty((1, 2048), device=x.device, dtype=torch.bfloat16)
    _dot_reduce[(2048 // bn,)](
        x,
        w,
        s,
        sw,
        ids,
        p,
        out,
        bn,
        words,
        ordered,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return out
