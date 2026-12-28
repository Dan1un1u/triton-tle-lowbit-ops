"""Decode Down with expert-wise accumulation along a single program's output columns.

Unlike decode_reduce, no rank-3 accumulator survives between successive experts.
Use the same dot4 and order of FP32 fused multiplications as decode_packet.
"""

import torch
import triton
import triton.language as tl
from decode_kernels import _dot4_add


@triton.jit
def _contribution(X, W, S, D, Ids, row, n, BN: tl.constexpr, WORDS: tl.constexpr):
    e = tl.load(Ids + row).to(tl.int32)
    valid = (e >= 0) & (e < 128)
    chan = tl.where(valid, e, 0) * 2048 + n
    k = tl.arange(0, WORDS)
    w = W.to(tl.pointer_type(tl.int32)) + chan[:, None] * 96 + k[None, :]
    a = X.to(tl.pointer_type(tl.int32)) + row * 96 + k
    acc = tl.full((BN, WORDS), 0, tl.int32)
    for j in tl.static_range(96 // WORDS):
        code = tl.load(a + j * WORDS)
        coeff = tl.load(w + j * WORDS)
        acc = _dot4_add(coeff, code[None, :], acc)
    sx = tl.load(S + row).to(tl.float32)
    d = tl.load(D + chan).to(tl.float32)
    y = (tl.sum(acc, 1).to(tl.float32) * sx * d).to(tl.bfloat16)
    return tl.where(valid, y.to(tl.float32), 0.0)


@triton.jit
def _expert_serial(
    X, W, S, D, Ids, P, Y, BN: tl.constexpr, WORDS: tl.constexpr, UNROLL: tl.constexpr
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    z = tl.full((BN,), 0.0, tl.float32)
    for base in range(0, 8, UNROLL):
        for lane in tl.static_range(UNROLL):
            j = base + lane
            v = _contribution(X, W, S, D, Ids, j, n, BN, WORDS)
            z = z + tl.load(P + j) * v
    tl.store(Y + n, z)


@triton.jit
def _expert_unroll(X, W, S, D, Ids, P, Y, BN: tl.constexpr, WORDS: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    z = tl.full((BN,), 0.0, tl.float32)
    for j in tl.static_range(8):
        v = _contribution(X, W, S, D, Ids, j, n, BN, WORDS)
        z = z + tl.load(P + j) * v
    tl.store(Y + n, z)


def run(args, weights, cfg, resources=None):
    x, w, s, d, ids = args
    bn, words, warps, unroll = cfg
    assert bn in (1, 2, 4, 8, 16, 32) and words in (8, 16, 32)
    assert x.shape == (8, 384) and w.shape == (128, 2048, 384)
    assert x.dtype == w.dtype == torch.int8
    assert all(a.is_contiguous() for a in (*args, weights))
    assert weights.dtype == torch.float32 and weights.numel() == ids.numel() == 8
    out = torch.empty((1, 2048), device=x.device, dtype=torch.bfloat16)
    op, extra = (_expert_unroll, []) if unroll == 8 else (_expert_serial, [unroll])
    f = op[(2048 // bn,)](
        *args,
        weights,
        out,
        bn,
        words,
        *extra,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if resources is not None:
        resources.update(regs=f.n_regs, spill=f.n_spills, shared=f.metadata.shared)
    return out
