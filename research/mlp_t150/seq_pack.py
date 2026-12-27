"""Vary physical K-panel layouts independently of arithmetic and route order.

These layouts are only valid for the two halves of the token-owned T150 shape.
A panel contains 64 consecutive K bytes. Quantization consumes all 384 columns.
"""

import torch
import triton
import triton.language as tl
import fanout
import seq_shard
import mlp_kernels as mk


def weights(w, fmt):
    if not fmt:
        return w
    t = w.view(128, 2, 3, 128, 32, 64)
    # E, paired N group, K panel, G/U, output channel, byte within K.
    perm = {
        1: (0, 2, 4, 1, 3, 5),
        2: (0, 1, 2, 4, 3, 5),
        3: (0, 4, 1, 2, 3, 5),
        4: (0, 2, 4, 3, 1, 5),
    }
    return t.permute(*perm[fmt]).contiguous().view_as(w)


@triton.jit
def _panel_expand(X, S, Inv, T, A):
    r = tl.program_id(0)
    i = tl.arange(0, 512)
    a = tl.load(X + r * 512 + i)
    u = tl.load(S + r)
    for n in tl.static_range(8):
        j = tl.load(Inv + r * 8 + n)
        k = (i // 16) * 32768 * 16 + j * 16 + i % 16
        tl.store(T + k, a)
        tl.store(A + j, u)


def expand(c, fmt):
    if not fmt:
        return fanout.expand(c.codes, c.scales, c.inv, 1, 512, 1)
    assert c.codes.is_contiguous() and c.codes.shape == (4096, 2048)
    t = torch.empty_like(c.x)
    s = torch.empty_like(c.s)
    _panel_expand[(4096,)](
        c.codes.view(torch.int32), c.scales, c.inv, t.view(torch.int32), s, num_warps=1
    )
    return t, s


@triton.jit
def _packed(
    X,
    W,
    XS,
    WS,
    Y,
    e,
    lo,
    hi,
    col,
    part,
    M: tl.constexpr,
    AX: tl.constexpr,
    F: tl.constexpr,
):
    start = tl.minimum(lo, 32768 - M)
    row = start + tl.arange(0, M)
    base = W + e.to(tl.int64) * 2048 * 768
    if AX:
        a = tl.make_block_ptr(X, (32768 * 32, 64), (64, 1), (start, 0), (M, 64), (1, 0))
    else:
        a = tl.make_block_ptr(X, (32768, 2048), (2048, 1), (start, 0), (M, 64), (1, 0))
    if F == 0:
        g = tl.make_block_ptr(
            base, (2048, 768), (1, 2048), (0, col * 128), (64, 128), (0, 1)
        )
        u = tl.make_block_ptr(
            base, (2048, 768), (1, 2048), (0, col * 128 + 384), (64, 128), (0, 1)
        )
    else:
        STRIDE: tl.constexpr = 128 if F == 4 else 64
        GROUP: tl.constexpr = 256 if F == 1 else (768 if F == 3 else 128)
        GU: tl.constexpr = (
            64
            if F == 4
            else (128 * 64 if F == 1 else (384 * 64 if F == 3 else 384 * 2048))
        )
        COLUMN: tl.constexpr = (
            128 * 64 if F == 3 else (128 * 2048 if F == 2 else 256 * 2048)
        )
        p = base + col * COLUMN
        g = tl.make_block_ptr(
            p, (64, GROUP * 32), (1, STRIDE), (0, 0), (64, 128), (0, 1)
        )
        u = tl.make_block_ptr(
            p + GU, (64, GROUP * 32), (1, STRIDE), (0, 0), (64, 128), (0, 1)
        )
    c = e * 768 + col * 128 + tl.arange(0, 128)
    sw = tl.load(WS + c).to(tl.float32)
    su = tl.load(WS + c + 384).to(tl.float32)
    v = tl.zeros((M, 128), tl.int32)
    y = tl.zeros((M, 128), tl.int32)
    for i in range(32):
        x = tl.load(a)
        w = tl.load(g)
        t = tl.load(u)
        v = tl.dot(x, w, v, out_dtype=tl.int32)
        y = tl.dot(x, t, y, out_dtype=tl.int32)
        if AX:
            a = tl.advance(a, (32768, 0))
        else:
            a = tl.advance(a, (0, 64))
        if F == 0:
            g = tl.advance(g, (64, 0))
            u = tl.advance(u, (64, 0))
        else:
            g = tl.advance(g, (0, GROUP))
            u = tl.advance(u, (0, GROUP))
    f = tl.load(XS + row).to(tl.float32)
    gate = (v.to(tl.float32) * f[:, None] * sw[None, :]).to(tl.bfloat16).to(tl.float32)
    up = (y.to(tl.float32) * f[:, None] * su[None, :]).to(tl.bfloat16).to(tl.float32)
    product = gate * tl.sigmoid(gate)
    product = tl.where(gate == 0.78515625, 0.5392377376556396, product)
    z = (product * up).to(tl.bfloat16)
    d = Y + (part * 32768 + row[:, None]) * 384 + col * 128 + tl.arange(0, 128)[None, :]
    tl.store(d, z, ((row >= lo) & (row < hi))[:, None])


@triton.jit
def _route(X, W, XS, WS, Y, e, lo, hi, col, part, AX: tl.constexpr, F: tl.constexpr):
    if hi - lo <= 128:
        _packed(X, W, XS, WS, Y, e, lo, hi, col, part, 128, AX, F)
    else:
        _packed(X, W, XS, WS, Y, e, lo, hi, col, part, 256, AX, F)


@triton.jit
def _panel_gate(
    X,
    W0,
    W1,
    XS,
    WS0,
    WS1,
    Ends,
    Tiles,
    Lookup,
    Y,
    AX: tl.constexpr,
    F0: tl.constexpr,
    F1: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // 6
    part = (pid // 3) % 2
    col = pid % 3
    e = tl.load(Lookup + tile)
    if e < 128:
        base = tl.load(Ends + e - 1, e > 0, 0)
        offset = tl.load(Tiles + e - 1, e > 0, 0)
        hi = tl.load(Ends + e)
        lo = base + (tile - offset) * 256
        if F0 == F1:
            if part == 0:
                W = W0
                WS = WS0
            else:
                W = W1
                WS = WS1
            _route(X, W, XS, WS, Y, e, lo, hi, col, part, AX, F0)
        elif part == 0:
            _route(X, W0, XS, WS0, Y, e, lo, hi, col, part, AX, F0)
        else:
            _route(X, W1, XS, WS1, Y, e, lo, hi, col, part, AX, F1)


@triton.jit
def _single_panel(
    X,
    W,
    XS,
    WS,
    Ends,
    Tiles,
    Lookup,
    Y,
    PART: tl.constexpr,
    AX: tl.constexpr,
    F: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // 3
    col = pid % 3
    e = tl.load(Lookup + tile)
    if e < 128:
        base = tl.load(Ends + e - 1, e > 0, 0)
        offset = tl.load(Tiles + e - 1, e > 0, 0)
        hi = tl.load(Ends + e)
        lo = base + (tile - offset) * 256
        _route(X, W, XS, WS, Y, e, lo, hi, col, PART, AX, F)


def gate(c, xs, weights, spec, info=None, quant=False):
    x, s = xs
    f, g = weights
    z = torch.empty_like(c.z)
    ax, i, j = spec
    grid = (c.gp[-1].numel() * 6,)
    params = (x, f, g, s, c.a[1], c.b[1], *c.gp, z)
    if spec == (0, 0, 0):
        op = seq_shard._two_halves[grid](
            *params, 256, num_warps=8, num_stages=2, enable_fp_fusion=False
        )
    elif i != j:
        # Both branch bodies in one launch required 176 KiB of shared memory.
        # Split here so each CTA only retains one physical weight decoder.
        for part, (v, sc, fmt) in enumerate(((f, c.a[1], i), (g, c.b[1], j))):
            op = _single_panel[(grid[0] // 2,)](
                x,
                v,
                s,
                sc,
                *c.gp,
                z,
                part,
                ax,
                fmt,
                num_warps=8,
                num_stages=2,
                enable_fp_fusion=False,
            )
            if info is not None:
                info[str(part)] = dict(
                    reg=op.n_regs, shared=op.metadata.shared, spill=op.n_spills
                )
    else:
        op = _panel_gate[grid](
            *params, ax, i, j, num_warps=8, num_stages=2, enable_fp_fusion=False
        )
    if info is not None and i == j:
        info.update(reg=op.n_regs, shared=op.metadata.shared, spill=op.n_spills)
    if not quant:
        return z
    q = torch.empty_like(c.q)
    t = torch.empty_like(c.t)
    mk._finish_packed[(32768,)](z, q, t, 2, num_warps=2, enable_fp_fusion=False)
    return q, t
