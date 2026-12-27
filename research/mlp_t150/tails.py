"""Measure sub-CTA row waste for the same stable expert schedule."""

import torch
import triton
import triton.language as tl

import mlp_kernels as mk
import down_store as ds


@triton.jit
def _tail_gate(
    X, W, XS, WS, Ends, Tiles, Lookup, Y, YS, SMALL: tl.constexpr, REVERSE: tl.constexpr
):
    pid = tl.program_id(0)
    tile = pid // 3
    column = pid % 3
    expert = tl.load(Lookup + tile)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        high = tl.load(Ends + expert)
        if REVERSE:
            tile = tl.load(Tiles + expert) - 1 - tile
        else:
            tile = tile - tl.load(Tiles + expert - 1, expert > 0, 0)
        low = left + tile * 256
        if SMALL and high - low <= 64:
            mk._twins_tile(
                X, W, XS, WS, Y, YS, expert, low, high, column, 64, 64, False
            )
        elif high - low <= 128:
            mk._twins_tile(
                X, W, XS, WS, Y, YS, expert, low, high, column, 128, 64, False
            )
        else:
            mk._twins_tile(
                X, W, XS, WS, Y, YS, expert, low, high, column, 256, 64, False
            )


@triton.jit
def _tail_down(
    X, W, S, SW, R, Out, Ends, Tiles, Owners, SMALL: tl.constexpr, REVERSE: tl.constexpr
):
    pid = tl.program_id(0)
    tile = pid // 4
    n = (pid % 4) * 512
    expert = tl.load(Owners + tile)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        end = tl.load(Ends + expert)
        if REVERSE:
            tile = tl.load(Tiles + expert) - 1 - tile
        else:
            tile = tile - tl.load(Tiles + expert - 1, expert > 0, 0)
        low = left + tile * 128
        if SMALL and end - low <= 32:
            ds._writeback(
                X,
                W,
                S,
                SW,
                R,
                Out,
                expert,
                low,
                end,
                n,
                32,
                512,
                64,
                True,
                False,
                "",
                1,
                False,
            )
        elif end - low <= 64:
            ds._writeback(
                X,
                W,
                S,
                SW,
                R,
                Out,
                expert,
                low,
                end,
                n,
                64,
                512,
                64,
                True,
                False,
                "",
                1,
                False,
            )
        else:
            ds._writeback(
                X,
                W,
                S,
                SW,
                R,
                Out,
                expert,
                low,
                end,
                n,
                128,
                512,
                64,
                True,
                False,
                "",
                1,
                False,
            )


def hardware(op):
    return dict(reg=op.n_regs, spill=op.n_spills, shared=op.metadata.shared)


def gate(c, x, s, plan, small, reverse, res=None):
    y = torch.empty((65536, 384), device=x.device, dtype=torch.bfloat16)
    q = torch.empty_like(y, dtype=torch.int8)
    scales = torch.empty(65536, device=x.device, dtype=torch.float32)
    op = _tail_gate[(plan[2].numel() * 3,)](
        x,
        c.w13_weight,
        s,
        c.w13_weight_scale,
        *plan,
        y,
        scales,
        small,
        reverse,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=False,
    )
    mk._finish_packed[(32768,)](y, q, scales, 2, num_warps=2, enable_fp_fusion=False)
    if res is not None:
        res.update(hardware(op))
    return q, scales


def down(c, q, s, routes, plan, small, reverse, res=None):
    y = torch.empty((65536, 2048), device=q.device, dtype=torch.bfloat16)
    op = _tail_down[(plan[2].numel() * 4,)](
        q,
        c.w2_weight,
        s,
        c.w2_weight_scale,
        routes,
        y,
        *plan,
        small,
        reverse,
        num_warps=16,
        num_stages=1,
        enable_fp_fusion=False,
    )
    if res is not None:
        res.update(hardware(op))
    return y
