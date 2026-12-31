"""Specialized W8A8 TP2 Decode. One CTA handles a slice of a single routed row."""

import torch
import triton
import triton.language as tl
from qwen3_int8.int8_gemm import _corex_dot4


@triton.jit
def _dot4_add(w, x, acc):
    return tl.inline_asm_elementwise(
        "ml_dot4_add_i32_i8 $0, $1, $2, $3",
        constraints="=r,r,r,r",
        args=[w, x, acc],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _routed_contracted(
    x,
    weight,
    sx,
    sw,
    ids,
    output,
    N: tl.constexpr,
    K: tl.constexpr,
    BN: tl.constexpr,
    WORDS: tl.constexpr,
    CHAIN: tl.constexpr,
    GROUP: tl.constexpr,
    BROADCAST: tl.constexpr,
):
    # All addressing fits int32: largest packed weight table is 50,331,648 words.
    tl.static_assert(K % (4 * WORDS) == 0)
    tl.static_assert(N % (BN * GROUP) == 0)
    pid = tl.program_id(0)
    route = pid // GROUP % 8
    e = tl.load(ids + route).to(tl.int32)
    valid = (e >= 0) & (e < 128)
    expert = tl.where(valid, e, 0)
    row = 0 if BROADCAST else route
    n = (pid // (8 * GROUP) * GROUP + pid % GROUP) * BN + tl.arange(0, BN)
    k = tl.arange(0, WORDS)
    wp = (
        weight.to(tl.pointer_type(tl.int32))
        + (expert * N + n[:, None]) * (K // 4)
        + k[None, :]
    )
    xp = x.to(tl.pointer_type(tl.int32)) + row * (K // 4) + k
    acc = tl.full((BN, WORDS), 0, tl.int32)
    for i in tl.static_range(K // (4 * WORDS)):
        w = tl.load(wp + i * WORDS)
        a = tl.load(xp + i * WORDS)
        if CHAIN:
            acc = _dot4_add(w, a[None, :], acc)
        else:
            acc = acc + _corex_dot4(w, a[None, :])
    scale = tl.load(sx + row).to(tl.float32)
    channel = tl.load(sw + expert * N + n).to(tl.float32)
    result = tl.sum(acc, 1).to(tl.float32) * scale * channel
    tl.store(output + route * N + n, tl.where(valid, result, 0.0))


def launch(x, w, s, sw, ids, out, cfg):
    n, k = w.shape[1:]
    bn, words, warps, chain, group = cfg
    return _routed_contracted[(8 * n // bn,)](
        x,
        w,
        s,
        sw,
        ids,
        out,
        n,
        k,
        bn,
        words,
        chain,
        group,
        k == 2048,
        num_warps=warps,
        enable_fp_fusion=False,
    )


def apply(x, w, s, sw, ids, cfg):
    out = torch.empty((8, w.size(1)), dtype=torch.bfloat16, device=x.device)
    launch(x, w, s, sw, ids, out, cfg)
    return out


# The original Gate kernel is preserved unless its mode is selected explicitly.
DOWN = (8, 16, 1, True, 1)
GATE = (1, 512, 1, False, 1)


class DecodeDot4:
    def __init__(self, original, mode):
        self.original = original
        self.mode = mode

    def __getitem__(self, grid):
        def execute(*args, **kwargs):
            x, w, s, sw, ids, out, n, k, experts, routes, bn, words, bcast = args
            if (
                routes != 8
                or experts != 128
                or (n, k) not in ((2048, 384), (768, 2048))
                or (k == 2048) != bcast
                or not (ids.is_contiguous() and x.is_contiguous() and w.is_contiguous())
                or x.dtype != torch.int8
                or w.dtype != torch.int8
                or out.dtype != torch.bfloat16
            ):
                raise ValueError("unsupported expert GEMV")
            if k == 2048 and self.mode == "down":
                return self.original[grid](*args, **kwargs)
            return launch(x, w, s, sw, ids, out, DOWN if k == 384 else GATE)

        return execute


def install(mode):
    from qwen3_int8 import t150_moe as tm

    assert mode in ("down", "both")
    tm._route_gemv_dot4 = DecodeDot4(tm._route_gemv_dot4, mode)
