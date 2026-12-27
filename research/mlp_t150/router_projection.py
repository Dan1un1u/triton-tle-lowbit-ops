"""Replicated BF16 projection diagnostic. Always check route IDs, including ties."""

import torch
import triton
import triton.language as tl


@triton.jit
def _router_mv(X, W, Y, BN: tl.constexpr, BK: tl.constexpr, CHAIN: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BN, BK), tl.float32)
    for j in tl.static_range(2048 // BK):
        x = tl.load(X + j * BK + k).to(tl.float32)
        w = tl.load(W + n[:, None] * 2048 + j * BK + k[None, :]).to(tl.float32)
        acc += w * x[None, :]
    tl.store(Y + n, tl.sum(acc, 1))


@triton.jit
def _router_tcu(X, W, Y, BN: tl.constexpr, BK: tl.constexpr):
    pn = tl.program_id(0)
    a = tl.make_block_ptr(W, (128, 2048), (2048, 1), (pn * BN, 0), (BN, BK), (1, 0))
    k = tl.arange(0, BK)
    acc = tl.zeros((BN, 16), tl.float32)
    for s in range(2048 // BK):
        w = tl.load(a)
        x = tl.load(X + s * BK + k)
        xv = tl.broadcast_to(x[:, None], BK, 16)
        acc = tl.dot(w, xv, acc, out_dtype=tl.float32)
        a = tl.advance(a, (0, BK))
    n = pn * BN + tl.arange(0, BN)
    col = tl.arange(0, 16)
    tl.store(Y + n[:, None] + col[None, :], acc, col[None, :] == 0)


def apply(x, w, bn, bk, warps, tcu):
    assert x.shape == (1, 2048) and w.shape == (128, 2048) and w.is_contiguous()
    assert w.dtype == x.dtype == torch.bfloat16
    out = torch.empty((1, 128), device=x.device, dtype=x.dtype)
    if tcu:
        _router_tcu[(128 // bn,)](x, w, out, bn, bk, num_warps=warps, num_stages=2)
    else:
        _router_mv[(128 // bn,)](x, w, out, bn, bk, False, num_warps=warps)
    return out
