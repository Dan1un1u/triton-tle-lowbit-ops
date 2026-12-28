"""Empirical weight-read controls on four actual routed Decode layers.

Compare sequential bandwidth, indirect reads with the same expert IDs, an
ablation that fetches activations and applies the real dot4 instruction, and
full GEMV. Logical weight bytes divided by elapsed time are NOT DRAM counters.
"""

import torch
import triton
import triton.language as tl
from qwen3_int8.int8_gemm import _corex_dot4


@triton.jit
def _walk(
    W,
    Id,
    Y,
    WORDS: tl.constexpr,
    B: tl.constexpr,
    INDIRECT: tl.constexpr,
    FRONT: tl.constexpr,
):
    pid = tl.program_id(0)
    if FRONT:
        route = pid // (WORDS // B)
        loc = pid % (WORDS // B)
    else:
        route = pid % 8
        loc = pid // 8
    if INDIRECT:
        e = tl.load(Id + route).to(tl.int32)
        expert = tl.where((e >= 0) & (e < 128), e, 0)
    else:
        expert = route
    i = expert * WORDS + loc * B + tl.arange(0, B)
    u = tl.load(W.to(tl.pointer_type(tl.int32)) + i)
    # Every bit contributes. Even 4096 packed words fit in a signed int32 here.
    red = tl.sum((u & 65535) + (u >> 16), 0)
    tl.store(Y + pid, red)


@triton.jit
def _routed(
    W,
    Id,
    X,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
    DOT: tl.constexpr,
):
    pid = tl.program_id(0)
    route = pid % 8
    e = tl.load(Id + route).to(tl.int32)
    expert = tl.where((e >= 0) & (e < 128), e, 0)
    row = 0 if K == 2048 else route
    n = pid // 8 * M + tl.arange(0, M)
    v = tl.arange(0, B)
    w = W.to(tl.pointer_type(tl.int32))
    x = X.to(tl.pointer_type(tl.int32))
    out = tl.full((M, B), 0, tl.int32)
    for j in tl.static_range(K // (4 * B)):
        words = j * B + v
        z = tl.load(w + (expert * N + n[:, None]) * (K // 4) + words[None, :])
        if DOT:
            a = tl.load(x + row * (K // 4) + words)
            out += _corex_dot4(z, a[None, :])
        else:
            out += (z & 65535) + (z >> 16)
    tl.store(Y + route * N + n, tl.sum(out, 1))


def control(xs, b=1024, indirect=True, front=False, warps=1):
    _, w, _, _, ids = xs
    words = w[0].numel() // 4
    assert words % b == 0 and ids.numel() == 8
    y = torch.empty(8 * (words // b), device=w.device, dtype=torch.int32)
    _walk[(y.numel(),)](w, ids, y, words, b, indirect, front, num_warps=warps)
    return y


def shape(xs, dot):
    x, w, _, _, ids = xs
    _, n, k = w.shape
    m, b = (2, 512) if k == 2048 else (8, 16)
    y = torch.empty((8, n), device=x.device, dtype=torch.int32)
    _routed[(8 * n // m,)](w, ids, x, y, n, k, m, b, dot, num_warps=1)
    return y
