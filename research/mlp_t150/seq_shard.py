"""Study sequence ownership for a *single* routed layer on one physical board.

Each die has a full INT8 copy of both input-checkpoint partitions only for this
experiment. The inner quantization and local sum boundaries remain exactly 384.
We compare with the production tensor split over the same natural routing.
"""

import torch
import triton
import triton.language as tl
import torch.distributed as dist
import mlp_kernels as mk
import down_store as ds
import tp_codec as tc


@triton.jit
def _two_halves(X, W0, W1, XS, WS0, WS1, Ends, Tiles, Lookup, Y, BM: tl.constexpr):
    pid = tl.program_id(0)
    tile = pid // 6
    column = pid % 3
    part = (pid // 3) % 2
    if part == 0:
        W = W0
        WS = WS0
    else:
        W = W1
        WS = WS1
    expert = tl.load(Lookup + tile)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        high = tl.load(Ends + expert)
        start = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = left + (tile - start) * BM
        if high - low <= BM // 2:
            _gate(X, W, XS, WS, Y, expert, low, high, column, part, BM // 2)
        else:
            _gate(X, W, XS, WS, Y, expert, low, high, column, part, BM)


@triton.jit
def _gate(X, W, XS, WS, Y, e, lo, hi, col, part, M: tl.constexpr):
    start = tl.minimum(lo, 32768 - M)
    z = mk._dot_twins(X, W, XS, WS, e, start, col, M, 64, 2, 32768)
    r = start + tl.arange(0, M)
    out = (
        Y + (part * 32768 + r[:, None]) * 384 + (col * 128 + tl.arange(0, 128))[None, :]
    )
    tl.store(out, z, (r >= lo)[:, None] & (r < hi)[:, None])


@triton.jit
def _two_down(
    X, W, S, SW, Route, Y, Ends, Tiles, Owners, M: tl.constexpr, N: tl.constexpr
):
    pid = tl.program_id(0)
    tile = pid // (4096 // N)
    n = (pid % (2048 // N)) * N
    part = (pid // (2048 // N)) % 2
    expert = tl.load(Owners + tile)
    if expert < 128:
        left = tl.load(Ends + expert - 1, expert > 0, 0)
        offset = tl.load(Tiles + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert) + part * 32768
        low = left + (tile - offset) * M + part * 32768
        which = expert + part * 128
        if stop - low <= M // 2:
            ds._writeback(
                X,
                W,
                S,
                SW,
                Route,
                Y,
                which,
                low,
                stop,
                n,
                M // 2,
                N,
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
                Route,
                Y,
                which,
                low,
                stop,
                n,
                M,
                N,
                64,
                True,
                False,
                "",
                1,
                False,
            )


@triton.jit
def _reduce_pair(X, W, Out, B: tl.constexpr):
    cols = tl.program_id(0) * B + tl.arange(0, B)
    p = tl.reshape(cols, (1, B))
    a = tc._local(X, W, p, 1, B, True)
    b = tc._local(X + 32768 * 2048, W, p, 1, B, True)
    tl.store(Out + cols, tl.reshape(a.to(tl.float32) + b.to(tl.float32), (B,)))


def gate(c, m=256, res=None):
    q = torch.empty((65536, 384), dtype=torch.int8, device=c.ec.device)
    s = torch.empty((65536,), dtype=torch.float32, device=q.device)
    v = torch.empty((65536, 384), dtype=torch.bfloat16, device=q.device)
    op = _two_halves[(c.plan[-1].numel() * 6,)](
        c.ec,
        c.w13_weight[:128],
        c.w13_weight[128:],
        c.es,
        c.w13_weight_scale[:128],
        c.w13_weight_scale[128:],
        *c.plan,
        v,
        m,
        num_warps=8,
        num_stages=2,
        enable_fp_fusion=False,
    )
    mk._finish_packed[(65536 // 2,)](v, q, s, 2, num_warps=2, enable_fp_fusion=False)
    if res is not None:
        res["gate"] = dict(regs=op.n_regs, smem=op.metadata.shared, spills=op.n_spills)
    return q, s


def down(c, q, s, m=256, n=256, res=None):
    y = torch.empty((65536, 2048), device=q.device, dtype=torch.bfloat16)
    op = _two_down[(c.plan[-1].numel() * (4096 // n),)](
        q,
        c.w2_weight,
        s,
        c.w2_weight_scale,
        c.routes,
        y,
        *c.plan,
        m,
        n,
        num_warps=16,
        num_stages=2,
        enable_fp_fusion=False,
    )
    if res is not None:
        res["down"] = dict(regs=op.n_regs, smem=op.metadata.shared, spills=op.n_spills)
    return y


def merge(x, w, b=512, warps=4):
    assert x.shape == (65536, 2048) and x.is_contiguous() and x.dtype == torch.bfloat16
    assert w.numel() == 32768 and w.is_contiguous() and w.dtype == torch.float32
    y = torch.empty((4096, 2048), device=x.device, dtype=torch.bfloat16)
    _reduce_pair[(4096 * 2048 // b,)](
        x, w, y, b, num_warps=warps, enable_fp_fusion=False
    )
    return y


def gather(y, group=None):
    out = torch.empty((y.shape[0] * 2, *y.shape[1:]), device=y.device, dtype=y.dtype)
    dist.all_gather_into_tensor(out, y, group=group)
    return out
