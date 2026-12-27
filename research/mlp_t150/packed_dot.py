"""Exact order-independent INT32 partials, packet width independent of the reduction lanes."""

import torch
import triton
import triton.language as tl
from decode_kernels import _dot4_add


@triton.jit
def _words(
    X,
    W,
    S,
    SW,
    IDS,
    OUT,
    N: tl.constexpr,
    K: tl.constexpr,
    B: tl.constexpr,
    L: tl.constexpr,
    V: tl.constexpr,
    ORDER: tl.constexpr,
    EARLY: tl.constexpr,
    PAIR: tl.constexpr,
):
    pid = tl.program_id(0)
    if ORDER:
        r = pid // (N // B)
        ix = pid % (N // B)
    else:
        r = pid % 8
        ix = pid // 8
    e = tl.load(IDS + r).to(tl.int32)
    valid = (e >= 0) & (e < 128)
    expert = tl.where(valid, e, 0)
    rows = 0 if K == 2048 else r
    j = ix * B + tl.arange(0, B)
    if EARLY:
        a = tl.load(S + rows)
        b = tl.load(SW + expert * N + j)
    dot = tl.full((B, L), 0, tl.int32)
    odd = tl.full((B, L), 0, tl.int32)
    wp = W.to(tl.pointer_type(tl.int32)) + (expert * N + j) * (K // 4)
    xp = X.to(tl.pointer_type(tl.int32)) + rows * (K // 4)
    for t in tl.static_range(K // (4 * L * V)):
        k = t * L * V + tl.arange(0, L * V)
        weight = tl.load(wp[:, None] + k[None, :])
        inputs = tl.load(xp + k)
        if V == 4:
            m0, m1 = tl.split(tl.reshape(weight, (B, L * 2, 2)))
            w0, w2 = tl.split(tl.reshape(m0, (B, L, 2)))
            w1, w3 = tl.split(tl.reshape(m1, (B, L, 2)))
            a0, a1 = tl.split(tl.reshape(inputs, (L * 2, 2)))
            x0, x2 = tl.split(tl.reshape(a0, (L, 2)))
            x1, x3 = tl.split(tl.reshape(a1, (L, 2)))
            dot = _dot4_add(w0, x0[None, :], dot)
            odd = _dot4_add(w1, x1[None, :], odd)
            dot = _dot4_add(w2, x2[None, :], dot)
            odd = _dot4_add(w3, x3[None, :], odd)
        elif V == 2:
            w0, w1 = tl.split(tl.reshape(weight, (B, L, 2)))
            x0, x1 = tl.split(tl.reshape(inputs, (L, 2)))
            dot = _dot4_add(w0, x0[None, :], dot)
            odd = _dot4_add(w1, x1[None, :], odd)
        else:
            if PAIR and t % 2 == 1:
                odd = _dot4_add(weight, inputs[None, :], odd)
            else:
                dot = _dot4_add(weight, inputs[None, :], dot)
    if not EARLY:
        a = tl.load(S + rows)
        b = tl.load(SW + expert * N + j)
    value = tl.sum(dot + odd, 1).to(tl.float32) * a.to(tl.float32) * b.to(tl.float32)
    tl.store(OUT + r * N + j, tl.where(valid, value, 0.0))


def apply(x, w, s, sw, ids, b, lanes, v, o, early, p, warps, res=None):
    _, n, k = w.shape
    assert k % (4 * lanes * v) == 0 and n % b == 0
    y = torch.empty((8, n), dtype=torch.bfloat16, device=x.device)
    op = _words[(8 * n // b,)](
        x,
        w,
        s,
        sw,
        ids,
        y,
        n,
        k,
        b,
        lanes,
        v,
        o,
        early,
        p,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    if res is not None:
        res.update(regs=op.n_regs, spills=op.n_spills)
    return y
