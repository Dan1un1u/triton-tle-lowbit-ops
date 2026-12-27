"""Eliminate the 128 MiB input expansion under identical twin Gate/Up epilogue."""

import torch
import triton
import triton.language as tl

from grouped import split
from mlp_kernels import _finish_packed


@triton.jit
def _address_tile(
    X,
    W,
    S,
    SW,
    R,
    Z,
    expert,
    low,
    stop,
    group,
    BM: tl.constexpr,
    BK: tl.constexpr,
    READ: tl.constexpr,
    SPLIT: tl.constexpr,
    ORDER: tl.constexpr,
    FORMAT: tl.constexpr,
    PACK: tl.constexpr,
):
    first = tl.minimum(low, 65536 - BM)
    outrow = first + tl.arange(0, BM)
    src = tl.load(R + outrow).to(tl.int32) // 8
    n = group * 128 + tl.arange(0, 128)
    k = tl.arange(0, BK)
    if FORMAT == 0:
        offset = src * 2048
    elif FORMAT == 1 or FORMAT == 2:
        # K-major slabs. A 2048-byte pitch otherwise selects very few
        # partitions when tokens of an expert have a sparse stride.
        offset = src * BK
    else:
        # Control: exactly the same addresses as make_block_ptr.
        offset = outrow * 2048
    if PACK:
        a = (
            X.to(tl.pointer_type(tl.int32))
            + offset[:, None] // 4
            + tl.arange(0, BK // 4)[None, :]
        )
        a = tl.max_contiguous(tl.multiple_of(a, (1, 4)), (1, 4))
    else:
        a = X + offset[:, None] + k[None, :]
        a = tl.max_contiguous(tl.multiple_of(a, (1, 16)), (1, 16))
    if FORMAT == 4:
        block = tl.make_block_ptr(
            X, (65536, 2048), (2048, 1), (first, 0), (BM, BK), (1, 0)
        )
    STEP: tl.constexpr = 8192 * BK if FORMAT == 1 or FORMAT == 2 else BK
    base = W + expert * (768 * 2048)
    g = tl.make_block_ptr(
        base, (2048, 768), (1, 2048), (0, group * 128), (BK, 128), (0, 1)
    )
    u = tl.make_block_ptr(
        base, (2048, 768), (1, 2048), (0, group * 128 + 384), (BK, 128), (0, 1)
    )
    sg = tl.load(SW + expert * 768 + n).to(tl.float32)
    su = tl.load(SW + expert * 768 + n + 384).to(tl.float32)
    ag = tl.zeros((BM, 128), tl.int32)
    au = tl.zeros((BM, 128), tl.int32)
    for i in range(2048 // BK):
        if ORDER:
            wg = tl.load(g)
            wu = tl.load(u)
        if FORMAT == 4:
            v = tl.load(block)
            block = tl.advance(block, (0, BK))
        elif PACK:
            u4 = tl.load(a + i * (STEP // 4), cache_modifier=READ)
            ac = tl.join((u4 & 255).to(tl.int8), ((u4 >> 16) & 255).to(tl.int8))
            bd = tl.join(((u4 >> 8) & 255).to(tl.int8), (u4 >> 24).to(tl.int8))
            v = tl.reshape(tl.join(ac, bd), (BM, BK))
        else:
            v = tl.load(a + i * STEP, cache_modifier=READ)
        if not ORDER:
            wg = tl.load(g)
            wu = tl.load(u)
        ag = tl.dot(v, wg, ag, out_dtype=tl.int32)
        au = tl.dot(v, wu, au, out_dtype=tl.int32)
        g = tl.advance(g, (BK, 0))
        u = tl.advance(u, (BK, 0))
    scale = tl.load(S + src).to(tl.float32)
    gate = (
        (ag.to(tl.float32) * scale[:, None] * sg[None, :])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    up = (
        (au.to(tl.float32) * scale[:, None] * su[None, :])
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    z = (gate * tl.sigmoid(gate) * up).to(tl.bfloat16)
    tl.store(
        Z + outrow[:, None] * 384 + n[None, :],
        z,
        ((outrow >= low) & (outrow < stop))[:, None],
    )


@triton.jit
def _address_gate(
    X,
    W,
    S,
    SW,
    R,
    Z,
    Ends,
    Tiles,
    Owners,
    BM: tl.constexpr,
    BK: tl.constexpr,
    READ: tl.constexpr,
    SPLIT: tl.constexpr,
    ORDER: tl.constexpr,
    FORMAT: tl.constexpr,
    PACK: tl.constexpr,
):
    pid = tl.program_id(0)
    tile = pid // 3
    group = pid % 3
    expert = tl.load(Owners + tile)
    if expert < 128:
        lo = tl.load(Ends + expert - 1, expert > 0, 0)
        stop = tl.load(Ends + expert)
        first = tl.load(Tiles + expert - 1, expert > 0, 0)
        low = lo + (tile - first) * BM
        if SPLIT and stop - low <= BM // 2:
            _address_tile(
                X,
                W,
                S,
                SW,
                R,
                Z,
                expert,
                low,
                stop,
                group,
                BM // 2,
                BK,
                READ,
                SPLIT,
                ORDER,
                FORMAT,
                PACK,
            )
        else:
            _address_tile(
                X,
                W,
                S,
                SW,
                R,
                Z,
                expert,
                low,
                stop,
                group,
                BM,
                BK,
                READ,
                SPLIT,
                ORDER,
                FORMAT,
                PACK,
            )


def gathered(
    c,
    bm=256,
    bk=64,
    warps=8,
    stages=2,
    read="",
    tail=True,
    order=False,
    res=None,
    layout=0,
    packed=False,
    cached=None,
    audit_ir=False,
):
    meta = split(c.counts, bm)
    partial = torch.empty((65536, 384), device=c.codes.device, dtype=torch.bfloat16)
    x = c.codes
    if layout == 1:
        x = x.view(8192, -1, bk).transpose(0, 1).contiguous()
    elif layout == 2:
        x = cached
    elif layout in (3, 4):
        x = c.ec
    k = _address_gate[(meta[2].numel() * 3,)](
        x,
        c.w13_weight,
        c.scales,
        c.w13_weight_scale,
        c.routes,
        partial,
        *meta,
        bm,
        bk,
        read,
        tail,
        order,
        layout,
        packed,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    q = torch.empty_like(partial, dtype=torch.int8)
    scale = torch.empty((65536,), device=c.codes.device, dtype=torch.float32)
    _finish_packed[(65536 // 2,)](
        partial, q, scale, 2, num_warps=2, enable_fp_fusion=False
    )
    if res is not None:
        if audit_ir and "ir" not in res:
            res["ir"] = instruction_counts(k)
        res.update(
            regs=k.n_regs,
            spills=k.n_spills,
            smem=k.metadata.shared,
            tcu="matrix.mad.i32" in k.asm.get("llir", ""),
        )
    return q, scale


def instruction_counts(k):
    from collections import Counter
    import re
    import hashlib

    r = {}
    for kind, v in k.asm.items():
        if isinstance(v, bytes):
            r[kind] = {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()}
        elif isinstance(v, str):
            terms = (
                Counter(re.findall(r"@([\w.]+)\(", v))
                if kind == "llir"
                else Counter(
                    re.findall(r"(?:tt|ttg|ttng|ttx|ix|iluvatar|gpu)\.[\w.]+", v)
                )
            )
            r[kind] = {
                "bytes": len(v),
                "sha256": hashlib.sha256(v.encode()).hexdigest(),
                "frequency": {n: t for n, t in terms.items() if t > 1},
                "load_vec": {
                    str(q): len(re.findall("load <" + str(q) + " x i8>", v))
                    for q in [2, 4, 8, 16, 32]
                },
            }
    return r
