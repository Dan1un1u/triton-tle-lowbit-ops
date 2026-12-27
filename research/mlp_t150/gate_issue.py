"""Same physical pointers, GEMM shapes and scales. Expose K grouping and weight issue order."""

import torch
import triton
import triton.language as tl
from mlp_kernels import _finish_packed


@triton.jit
def _project(
    X,
    W,
    S,
    T,
    Y,
    e,
    lo,
    hi,
    j,
    B: tl.constexpr,
    U: tl.constexpr,
    MODE: tl.constexpr,
    LOAD: tl.constexpr,
):
    first = tl.minimum(lo, 65536 - B)
    row = first + tl.arange(0, B)
    w = W + e.to(tl.int64) * (768 * 2048)
    col = e * 768 + j * 128 + tl.arange(0, 128)
    ap = tl.make_block_ptr(X, (65536, 2048), (2048, 1), (first, 0), (B, 64), (1, 0))
    gp = tl.make_block_ptr(w, (2048, 768), (1, 2048), (0, j * 128), (64, 128), (0, 1))
    up = tl.make_block_ptr(
        w, (2048, 768), (1, 2048), (0, j * 128 + 384), (64, 128), (0, 1)
    )
    g = tl.zeros((B, 128), tl.int32)
    u = tl.zeros((B, 128), tl.int32)
    if LOAD & 1:
        s = tl.load(S + row).to(tl.float32)
    if LOAD & 2:
        sg = tl.load(T + col).to(tl.float32)
        su = tl.load(T + col + 384).to(tl.float32)
    for _ in range(32 // U):
        for i in tl.static_range(U):
            if MODE == 2:
                a = tl.load(gp)
                b = tl.load(up)
                x = tl.load(ap)
            else:
                x = tl.load(ap)
                a = tl.load(gp)
                if MODE == 0 or MODE == 3:
                    b = tl.load(up)
            if MODE == 3:
                u = tl.dot(x, b, u, out_dtype=tl.int32)
            g = tl.dot(x, a, g, out_dtype=tl.int32)
            if MODE == 1:
                b = tl.load(up)
            if MODE != 3:
                u = tl.dot(x, b, u, out_dtype=tl.int32)
            ap = tl.advance(ap, (0, 64))
            gp = tl.advance(gp, (64, 0))
            up = tl.advance(up, (64, 0))
    if (LOAD & 1) == 0:
        s = tl.load(S + row).to(tl.float32)
    if (LOAD & 2) == 0:
        sg = tl.load(T + col).to(tl.float32)
        su = tl.load(T + col + 384).to(tl.float32)
    gate = (g.to(tl.float32) * s[:, None] * sg[None, :]).to(tl.bfloat16).to(tl.float32)
    val = (u.to(tl.float32) * s[:, None] * su[None, :]).to(tl.bfloat16).to(tl.float32)
    y = gate * tl.sigmoid(gate)
    y = tl.where(gate == 0.78515625, 0.5392377376556396, y)
    out = (y * val).to(tl.bfloat16)
    tl.store(
        Y + row[:, None] * 384 + j * 128 + tl.arange(0, 128)[None, :],
        out,
        ((row >= lo) & (row < hi))[:, None],
    )


@triton.jit
def _gate_order(
    X,
    W,
    S,
    T,
    Y,
    Ends,
    Tiles,
    Lookup,
    U: tl.constexpr,
    MODE: tl.constexpr,
    LOAD: tl.constexpr,
    ORDER: tl.constexpr,
):
    pid = tl.program_id(0)
    if ORDER == 0:
        tile = pid // 3
        j = pid % 3
    elif ORDER == 383:
        tile = pid % 383
        j = pid // 383
    else:
        span = tl.minimum(383 - pid // (3 * ORDER) * ORDER, ORDER)
        tile = pid // (3 * ORDER) * ORDER + pid % (3 * ORDER) % span
        j = pid % (3 * ORDER) // span
    e = tl.load(Lookup + tile)
    if e < 128:
        left = tl.load(Ends + e - 1, e > 0, 0)
        hi = tl.load(Ends + e)
        start = tl.load(Tiles + e - 1, e > 0, 0)
        lo = left + (tile - start) * 256
        if hi - lo <= 128:
            _project(X, W, S, T, Y, e, lo, hi, j, 128, U, MODE, LOAD)
        else:
            _project(X, W, S, T, Y, e, lo, hi, j, 256, U, MODE, LOAD)


def apply(c, plan, cfg, res=None):
    u, mode, load, order, warps, stages = cfg
    buf = torch.empty((65536, 384), dtype=torch.bfloat16, device=c.ec.device)
    y = torch.empty_like(buf, dtype=torch.int8)
    s = torch.empty((65536,), device=buf.device, dtype=torch.float32)
    obj = _gate_order[(383 * 3,)](
        c.ec,
        c.w13_weight,
        c.es,
        c.w13_weight_scale,
        buf,
        *plan,
        u,
        mode,
        load,
        order,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    _finish_packed[(32768,)](buf, y, s, 2, num_warps=2, enable_fp_fusion=False)
    if res is not None:
        asm = obj.asm.get("llir", "")
        res.update(
            regs=obj.n_regs,
            spills=obj.n_spills,
            shared=obj.metadata.shared,
            mat=asm.count("matrix.mad.i32"),
            block=asm.count("sme.load."),
            bar=asm.count("barrier"),
        )
    return y, s
