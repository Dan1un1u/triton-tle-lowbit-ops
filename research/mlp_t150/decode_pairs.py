"""Exact Decode Gate/Up pair and row-quantization boundaries on BI-V150."""

import torch
import triton
import triton.language as tl
from decode_kernels import _dot4_add
from portable.swiglu import _swiglu_codes, _swiglu_store_pair
from rounding import _silu


@triton.jit
def _project_act(
    X,
    W,
    S,
    SW,
    Ids,
    Out,
    BN: tl.constexpr,
    WORDS: tl.constexpr,
    ORDER: tl.constexpr,
    SILU: tl.constexpr,
):
    p = tl.program_id(0)
    tl.static_assert(512 % WORDS == 0 and 384 % (BN * ORDER) == 0)
    route = (p // ORDER) % 8
    c = (p // (8 * ORDER) * ORDER + p % ORDER) * BN + tl.arange(0, BN)
    expert = tl.load(Ids + route).to(tl.int32)
    valid = (expert >= 0) & (expert < 128)
    offset = tl.where(valid, expert, 0) * 768 + c
    k = tl.arange(0, WORDS)
    wp = W.to(tl.pointer_type(tl.int32)) + offset[:, None] * 512 + k[None, :]
    xp = X.to(tl.pointer_type(tl.int32)) + k
    gate = tl.full((BN, WORDS), 0, tl.int32)
    up = tl.full((BN, WORDS), 0, tl.int32)
    for j in tl.static_range(512 // WORDS):
        x = tl.load(xp + j * WORDS)
        g = tl.load(wp + j * WORDS)
        u = tl.load(wp + (384 * 512) + j * WORDS)
        gate = _dot4_add(g, x[None, :], gate)
        up = _dot4_add(u, x[None, :], up)
    sx = tl.load(S).to(tl.float32)
    sg = tl.load(SW + offset).to(tl.float32)
    su = tl.load(SW + offset + 384).to(tl.float32)
    r = (tl.sum(gate, 1).to(tl.float32) * sx * sg).to(tl.bfloat16).to(tl.float32)
    v = (tl.sum(up, 1).to(tl.float32) * sx * su).to(tl.bfloat16).to(tl.float32)
    if SILU == 1:
        a = _silu(r, 1)
    elif SILU == 2:
        a = tl.where(r == 0.78515625, 0.5392377376556396, r * tl.sigmoid(r))
    else:
        a = r
    tl.store(Out + route * 384 + c, tl.where(valid, a * v, 0.0))


@triton.jit
def _repack(X, Q, S):
    r = tl.program_id(0)
    c = tl.arange(0, 512)
    v = tl.load(X + r * 384 + c, c < 384, 0.0).to(tl.float32)
    scale = tl.max(tl.abs(v), 0) * (1.0 / 127.0)
    tl.store(Q + r * 384 + c, _swiglu_codes(v, scale), c < 384)
    tl.store(S + r, scale)


@triton.jit
def _sw_pair(src, M: tl.constexpr):
    t = tl.load(src)
    a = (t & 65535).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    b = (t >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    if M != 0:
        s = tl.load(src + 192)
        u = (s & 65535).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        v = (s >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
        if M == 1:
            x = _silu(a, 1)
            y = _silu(b, 1)
        else:
            x = tl.where(a == 0.78515625, 0.5392377376556396, a * tl.sigmoid(a))
            y = tl.where(b == 0.78515625, 0.5392377376556396, b * tl.sigmoid(b))
        return (x * u).to(tl.bfloat16).to(tl.float32), (y * v).to(tl.bfloat16).to(
            tl.float32
        )
    else:
        return a, b


@triton.jit
def _decode_six(X, Q, S, M: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, 64)
    src = X.to(tl.pointer_type(tl.uint32)) + r * (192 if M == 0 else 384) + c
    a, b = _sw_pair(src, M)
    d, e = _sw_pair(src + 64, M)
    f, g = _sw_pair(src + 128, M)
    a1 = tl.maximum(tl.abs(a), tl.abs(b))
    a2 = tl.maximum(tl.abs(d), tl.abs(e))
    a3 = tl.maximum(tl.abs(f), tl.abs(g))
    s = tl.max(tl.maximum(tl.maximum(a1, a2), a3), 0) * (1.0 / 127.0)
    dest = Q.to(tl.pointer_type(tl.uint16)) + r * 192 + c
    _swiglu_store_pair(dest, a, b, s)
    _swiglu_store_pair(dest + 64, d, e, s)
    _swiglu_store_pair(dest + 128, f, g, s)
    tl.store(S + r + c, s, c == 0)


def save(res, tag, obj):
    if res is not None:
        res[tag] = dict(regs=obj.n_regs, spills=obj.n_spills, smem=obj.metadata.shared)


def fused(args, cfg, res=None):
    x, w, s, sw, idx = args
    assert x.shape == (1, 2048) and w.shape == (128, 768, 2048) and idx.numel() == 8
    bn, words, warps, order, m = cfg
    out = torch.empty((8, 384), device=x.device, dtype=torch.bfloat16)
    save(
        res,
        "pair",
        _project_act[(8 * 384 // bn,)](
            x,
            w,
            s,
            sw,
            idx,
            out,
            bn,
            words,
            order,
            m,
            num_warps=warps,
            enable_fp_fusion=False,
        ),
    )
    return out


def quant(act, mode=0, warps=1, six=False, res=None):
    assert (
        act.shape == (8, 768 if mode else 384)
        and act.dtype == torch.bfloat16
        and act.is_contiguous()
    )
    y = torch.empty((8, 384), device=act.device, dtype=torch.int8)
    s = torch.empty(8, device=act.device, dtype=torch.float32)
    if six:
        obj = _decode_six[(8,)](act, y, s, mode, num_warps=1, enable_fp_fusion=False)
    else:
        assert mode == 0
        obj = _repack[(8,)](act, y, s, num_warps=warps, enable_fp_fusion=False)
    save(res, "quant", obj)
    return y, s
