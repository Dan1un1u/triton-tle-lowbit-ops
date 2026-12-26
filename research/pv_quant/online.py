"""Online PV experiments on T150 frozen Q/K/V. No global peak scan or page sort."""

import hashlib
import json
import math
import os
import sys
from statistics import median

import torch
import triton
import triton.language as tl

from head import Replay, _load_page_tile, base, once
from pv_policy import PLANS, resolve

FROZEN_HASH = "fc8c0c4a87b249b765bc86150ae16e4d14edaf24b30c662dbe849b568788aa6d"


@tl.core.extern
def rcp(x, _semantic=None):
    return tl.core.extern_elementwise(
        "",
        "",
        [x],
        {(tl.float32,): ("llvm.nvvm.rcp.approx.ftz.f", tl.float32)},
        is_pure=True,
        _semantic=_semantic,
    )


@triton.jit
def _edge(
    q,
    qs,
    kp,
    ksp,
    vb,
    page,
    kv,
    relative,
    total,
    mass,
    B: tl.constexpr,
    MASK: tl.constexpr,
    NATURAL: tl.constexpr = False,
):
    cols = tl.arange(0, 128)
    off = page * 2 + kv
    k = _load_page_tile(kp, off * 16384, 0, 128, 128, 128, 128, False)
    ks = tl.load(ksp + off * 128 + cols)
    s = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
    v = _load_page_tile(vb, off * 16384, 0, 128, 128, 1, 128, True)
    s = s * (qs[:, None] * ks[None, :])
    if MASK:
        s = tl.where(cols[None, :] <= relative[:, None], s, -float("inf"))
    w = tl.exp2(s)
    page_sum = tl.sum(w, axis=1)
    mass += page_sum
    factor = tl.maximum(page_sum, 1.0e-30) * (1.0 / 1024.0)
    p = (w * rcp(factor)[:, None]).to(tl.float16)
    if NATURAL:
        total = tl.fma(tl.dot(p, v, out_dtype=tl.float32), factor[:, None], total)
        return total, mass
    w = tl.reshape(
        tl.permute(tl.reshape(p, (B // 16, 4, 4, 128)), (0, 2, 1, 3)),
        (B, 128),
    )
    factor = tl.reshape(
        tl.permute(tl.reshape(factor, (B // 16, 4, 4)), (0, 2, 1)), (B,)
    )
    total = tl.fma(tl.dot(w, v, out_dtype=tl.float32), factor[:, None], total)
    return total, mass


@triton.jit
def _step(
    q,
    qs,
    kp,
    ksp,
    vp,
    vsp,
    sums,
    page,
    kv,
    relative,
    total,
    mass,
    B: tl.constexpr,
    PHASE: tl.constexpr,
    STATIC: tl.constexpr = False,
):
    cols = tl.arange(0, 128)
    off = page * 2 + kv
    k = _load_page_tile(kp, off * 16384, 0, 128, 128, 128, 128, False)
    ks = tl.load(ksp + off * 128 + cols)
    s = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
    v = _load_page_tile(vp, off * 16384, 0, 128, 128, 1, 128, True)
    s = s * (qs[:, None] * ks[None, :])
    w = tl.exp2(s)
    mass += tl.sum(w, axis=1)
    if STATIC:
        t = w
    else:
        vs = tl.load(vsp + off * 128 + cols)
        t = w * vs[None, :]
    peak = tl.maximum(tl.max(t, axis=1), 1.0e-30)
    # PHASE=0 uses [0,127] directly, so no unsigned dot correction.
    # 12582784 = 1.5 * 2**23 - 128. Its fp32 ulp is 1. The low
    # byte of the FMA is roundEven(t * 255 / peak) - 128 in two's complement.
    step = peak * (1.0 / 127.0 if PHASE == 0 else 1.0 / 255.0)
    inv = rcp(step)
    if PHASE > 1:
        # Each column gets a different fixed rounding threshold. Use byte 1
        # of the FMA, keeping the lowest byte for sub-code resolution.
        if PHASE == 12 or PHASE == 14:
            u = (cols * 5) & 15
            phase = tl.where(
                (u < 2) | (u >= 14), 16 * u + 8, PHASE * u + (128 - 15 * PHASE // 2)
            ).to(tl.float32)
        elif PHASE == 97:
            phase = (((cols * 97) & 127) * 2 + 1).to(tl.float32)
        else:
            phase = (((cols * PHASE) & 15) * 16 + 8).to(tl.float32)
        tmp = tl.fma(t, (inv * 256.0)[:, None], (12550144.0 + phase)[None, :])
        code = (tmp.to(tl.int32, bitcast=True) >> 8).to(tl.int8)
    else:
        magic = tl.fma(t, inv[:, None], 12582912.0 if PHASE == 0 else 12582784.0)
        code = magic.to(tl.int32, bitcast=True).to(tl.int8)
    # Match the row order of the INT8 MMA. Apply the same involution to
    # the recovery scale, the FP16 edge pages and the final denominator.
    code = tl.reshape(
        tl.permute(tl.reshape(code, (B // 16, 4, 4, 128)), (0, 2, 1, 3)), (B, 128)
    )
    ri = tl.arange(0, B)
    swap = ri // 16 * 16 + ri % 4 * 4 + ri // 4 % 4
    step = tl.gather(step, swap, axis=0)
    if PHASE == 0:
        prod = tl.dot(code, v, out_dtype=tl.int32)
    else:
        bias = tl.load(sums + off * 128 + cols)
        initial = tl.broadcast_to(bias[None, :], (B, 128))
        prod = tl.dot(code, v, initial, out_dtype=tl.int32)
    total = tl.fma(prod.to(tl.float32), step[:, None], total)
    return total, mass


@triton.jit
def kernel(
    qp,
    qsp,
    kp,
    ksp,
    vp,
    vsp,
    sums,
    vb,
    gate,
    bits,
    output,
    scale: tl.constexpr,
    pages: tl.constexpr,
    B: tl.constexpr,
    PREFIX: tl.constexpr,
    SUFFIX: tl.constexpr,
    PHASE: tl.constexpr,
    STATIC: tl.constexpr = False,
):
    ok = (
        (tl.load(gate) <= 65504.0 / 127.0)
        & (tl.load(gate + 1) >= 0.0)
        & (tl.load(gate + 2) <= 1024.0)
    )
    if ~ok:
        tl.store(bits + tl.program_id(0) * 2 + tl.program_id(1), 1)
        return
    rev = 65536 // B - 1 - tl.program_id(0)
    kv = tl.program_id(1)
    rows = tl.arange(0, B)
    cols = tl.arange(0, 128)
    first = rev * (B // 8)
    tid = kv * 65536 + rev * B
    q = _load_page_tile(qp, 0, tid, 131072, 128, 128, B, False)
    qs = tl.load(qsp + tid + rows) * scale
    total = tl.zeros((B, 128), tl.float32)
    mass = tl.zeros((B,), tl.float32)
    stop = pages - 64 + first // 128
    rel = first % 128 + rows // 8
    # Only the last visible page needs a causal mask. The query block
    # never straddles two pages (64 query tokens per CTA).
    for page in range(PREFIX, stop - tl.maximum(SUFFIX - 1, 0)):
        total, mass = _step(
            q,
            qs,
            kp,
            ksp,
            vp,
            vsp,
            sums,
            page,
            kv,
            rel,
            total,
            mass,
            B,
            PHASE,
            STATIC,
        )
    # Prefix and moving suffix can overlap on the first chunk.
    count = (
        tl.minimum(stop, PREFIX + SUFFIX - 1) if pages == 64 else PREFIX + SUFFIX - 1
    )
    for j in range(count):
        page = tl.where(j < PREFIX, j, stop - (count - j))
        total, mass = _edge(q, qs, kp, ksp, vb, page, kv, rel, total, mass, B, False)
    total, mass = _edge(q, qs, kp, ksp, vb, stop, kv, rel, total, mass, B, True)
    ri = rows // 16 * 16 + rows % 4 * 4 + rows // 4 % 4
    mass = tl.reshape(tl.permute(tl.reshape(mass, (B // 16, 4, 4)), (0, 2, 1)), (B,))
    dst = (first + ri // 8) * 16 + kv * 8 + ri % 8
    valid = (mass >= 8.470329472543003e-22) & (mass <= 1.2089258196146292e24)
    bad = tl.min(valid.to(tl.int32), axis=0) == 0
    tl.store(bits + tl.program_id(0) * 2 + kv, bad.to(tl.int8))
    result = total / mass[:, None]
    if STATIC:
        # Only the research replay supplies [scale, center] instead of token scales.
        sv = tl.load(vsp + kv * 128 + cols)
        center = tl.load(vsp + 256 + kv * 128 + cols)
        result = (result + center[None, :]) * sv[None, :]
    tl.store(output + dst[:, None] * 128 + cols[None, :], result)


@triton.jit
def floating_window(
    qp,
    kp,
    vb,
    qsp,
    ksp,
    ve,
    gate,
    bits,
    output,
    scale: tl.constexpr,
    pages: tl.constexpr,
    B: tl.constexpr,
    PREFIX: tl.constexpr,
    SUFFIX: tl.constexpr,
):
    # Paired control. Keep the same stage, tile, window, exp2, denominator,
    # FP16 protected pages and fallback. Only the interior PV is BF16.
    ok = (
        (tl.load(gate) <= 65504.0 / 127.0)
        & (tl.load(gate + 1) >= 0.0)
        & (tl.load(gate + 2) <= 1024.0)
    )
    if ~ok:
        tl.store(bits + tl.program_id(0) * 2 + tl.program_id(1), 1)
        return
    rev = 65536 // B - 1 - tl.program_id(0)
    kv = tl.program_id(1)
    rows = tl.arange(0, B)
    cols = tl.arange(0, 128)
    first = rev * (B // 8)
    tid = kv * 65536 + rev * B
    q = _load_page_tile(qp, 0, tid, 131072, 128, 128, B, False)
    qs = tl.load(qsp + tid + rows) * scale
    total = tl.zeros((B, 128), tl.float32)
    mass = tl.zeros((B,), tl.float32)
    stop = pages - 64 + first // 128
    rel = first % 128 + rows // 8
    for page in range(PREFIX, stop - (SUFFIX - 1)):
        off = page * 2 + kv
        k = _load_page_tile(kp, off * 16384, 0, 128, 128, 128, 128, False)
        ks = tl.load(ksp + off * 128 + cols)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
        v = _load_page_tile(vb, off * 16384, 0, 128, 128, 1, 128, True)
        w = tl.exp2(s * (qs[:, None] * ks[None, :]))
        mass += tl.sum(w, axis=1)
        total = tl.dot(w.to(tl.bfloat16), v, total, out_dtype=tl.float32)
    count = (
        tl.minimum(stop, PREFIX + SUFFIX - 1) if pages == 64 else PREFIX + SUFFIX - 1
    )
    for j in range(count):
        page = tl.where(j < PREFIX, j, stop - (count - j))
        total, mass = _edge(
            q, qs, kp, ksp, ve, page, kv, rel, total, mass, B, False, True
        )
    total, mass = _edge(q, qs, kp, ksp, ve, stop, kv, rel, total, mass, B, True, True)
    dst = (first + rows // 8) * 16 + kv * 8 + rows % 8
    valid = (mass >= 8.470329472543003e-22) & (mass <= 1.2089258196146292e24)
    bad = tl.min(valid.to(tl.int32), axis=0) == 0
    tl.store(bits + tl.program_id(0) * 2 + kv, bad.to(tl.int8))
    tl.store(output + dst[:, None] * 128 + cols[None, :], total / mass[:, None])


@triton.jit
def _both(
    k,
    v,
    ks,
    vs,
    table,
    ok,
    ov,
    oks,
    ovs,
    vb,
    ve,
    bias,
    NK: tl.constexpr,
    SK: tl.constexpr,
    SV: tl.constexpr,
    SKS: tl.constexpr,
    SVS: tl.constexpr,
    R: tl.constexpr,
    TRANSPOSED: tl.constexpr,
    HALF_TAIL: tl.constexpr,
    DEBIAS: tl.constexpr,
    meta=None,
    RECODE: tl.constexpr = False,
):
    tile = tl.program_id(0)
    group = tl.program_id(1)
    idx = tl.program_id(2)
    page = tl.load(table + idx)
    valid = (page >= 0) & (page < NK)
    page = tl.where(valid, page, 0).to(tl.int64)
    c = tl.arange(0, 128)
    r = tile * R + tl.arange(0, R)
    h = idx * 2 + group
    key = tl.load(k + page * SK + (r[:, None] * 2 + group) * 128 + c[None, :], valid, 0)
    tl.store(ok + h * 16384 + r[:, None] * 128 + c[None, :], key)
    if TRANSPOSED:
        vindex = group * 16384 + r[:, None] * 128 + c[None, :]
    else:
        # Standard [page, token, KV head, column] storage in the frozen single-op harness.
        vindex = (c[None, :] * 2 + group) * 128 + r[:, None]
    val = tl.load(v + page * SV + vindex, valid, 0)
    scale = tl.load(vs + page * SVS + c * 2 + group, valid, 0.0)
    dst = h * 16384 + r[:, None] * 128 + c[None, :]
    if meta is not None:
        channel = group * 128 + r
        sv = tl.load(meta + channel)
        center = tl.load(meta + channel + 256)
        if RECODE:
            real = val.to(tl.float32) * scale[None, :]
            tl.store(vb + dst, real)
            vf = tl.div_rn(real, sv[:, None]) - center[:, None]
            clamped = tl.maximum(-127.0, tl.minimum(127.0, vf))
            val = (clamped + 12582912.0).to(tl.int32, bitcast=True).to(tl.int8)
        else:
            vf = val.to(tl.float32) - center[:, None]
            tl.store(vb + dst, val.to(tl.float32) * sv[:, None])
            val = tl.maximum(-128.0, tl.minimum(127.0, vf)).to(tl.int8)
    else:
        vf = val.to(tl.float32) * scale[None, :]
        tl.store(vb + dst, vf)
    tl.store(ov + dst, val)
    if HALF_TAIL:  # noqa: SIM102 - drop unused FP16 I/O at compile time
        if (idx < 2) | (idx >= tl.num_programs(2) - 64 - HALF_TAIL + 1):
            tl.store(ve + dst, vf)
    if bias is not None:
        vsum = tl.sum(val.to(tl.int32), axis=1)
        bias0 = vsum * 128
        if DEBIAS:
            # Subtract 1/4 of the known column offset, rounded once per page.
            u = (c * 5) & 15
            if DEBIAS == 14:
                delta = tl.where((u < 2) | (u >= 14), 16 * u - 120, 14 * u - 105)
            else:
                delta = 16 * u - 120
            offset = tl.sum(val.to(tl.int32) * delta[None, :], axis=1)
            bias0 -= (offset + 511 + ((offset >> 10) & 1)) >> 10
        tl.store(bias + h * 128 + r, bias0)
    kscale = tl.load(ks + page * SKS + r * 2 + group, valid, -1.0)
    vscale = tl.load(vs + page * SVS + r * 2 + group, valid, 0.0)
    if RECODE:
        # Route the entire chunk to the unmodified dynamic-value fallback on FP16 overflow.
        large = tl.max(tl.max(tl.abs(vf), axis=1), axis=0) > 65504.0
        vscale = tl.where(large, 1.0e8, vscale)
    tl.store(oks + h * 128 + r, kscale)
    tl.store(ovs + h * 128 + r, vscale)


@triton.jit
def _summarize(
    q, k, ks, vs, gate, R: tl.constexpr, B: tl.constexpr, scale: tl.constexpr
):
    j = tl.arange(0, B)
    kvals = tl.load(ks + j, j < R, float("inf"))
    vvals = tl.load(vs + j, j < R, -float("inf"))
    qs = tl.max(tl.load(q + tl.arange(0, 4096)), axis=0)
    kr = tl.arange(0, 2048)
    ka = tl.max(tl.load(k + kr, kr < R // 32, 0.0), axis=0)
    minscale = tl.min(kvals, axis=0)
    maxscale = tl.max(vvals, axis=0)
    tl.store(gate, maxscale)
    tl.store(gate + 1, minscale)
    tl.store(gate + 2, tl.sqrt(qs * ka) * scale)


def bound_reduce(o, ql, kl):
    base._norm_bound_partials[(4096,)](o.q, o.qs, ql, 131072, False, num_warps=4)
    base._norm_bound_partials[(o.p * 8,)](o.k, o.ks, kl, o.p * 256, True, num_warps=4)
    _summarize[(1,)](
        ql,
        kl,
        o.ks,
        o.vs,
        o.gate,
        o.p * 256,
        triton.next_power_of_2(o.p * 256),
        o.d["scale"],
        num_warps=32,
    )


def fused_stage(o, sums, ve, tail, partials, debias):
    """Read physical KV pages once and build all buffers needed by both routes."""
    k, v, ks, vs = o.raw
    _both[(16, 2, o.p)](
        k,
        v,
        ks,
        vs,
        o.table,
        o.k,
        o.v,
        o.ks,
        o.vs,
        o.vb,
        ve,
        sums,
        k.shape[0],
        *[x.stride(0) for x in o.raw],
        8,
        getattr(o, "transposed", True),
        tail,
        debias,
        getattr(o, "direct_meta", None),
        getattr(o, "block_v", False),
        num_warps=1,
    )
    bound_reduce(o, *partials)


class OnlinePV:
    """Unchanged cache. Temporary per-call scratch belongs to this object."""

    def __init__(self, o, plan):
        self.o = o
        self.plan = plan
        if not (plan.prefix == 2 and plan.suffix >= 2 and plan.suffix <= 32):
            raise ValueError("Expected two prefix pages and 2–32 recent pages")
        self.partials = (o.gate.new_empty((4096,)), o.gate.new_empty((2048,)))
        self.sums = o.ks.new_empty((o.p, 2, 128), dtype=torch.int32)
        self.edge = torch.empty_like(o.vb, dtype=torch.float16)

    def stage(self):
        p = self.plan
        fused_stage(
            self.o,
            None if p.phase == 0 and hasattr(self.o, "direct_meta") else self.sums,
            self.edge,
            p.suffix,
            self.partials,
            p.phase if p.debias else 0,
        )

    def args(self, flags, out):
        o, p = self.o, self.plan
        if p.float_interior:
            return (
                o.q,
                o.k,
                o.vb,
                o.qs,
                o.ks,
                self.edge,
                o.gate,
                flags,
                out,
                o.scale,
                o.p,
                512,
                p.prefix,
                p.suffix,
            )
        return (
            o.q,
            o.qs,
            o.k,
            o.ks,
            o.v,
            o.vs,
            self.sums,
            self.edge,
            o.gate,
            flags,
            out,
            o.scale,
            o.p,
            512,
            p.prefix,
            p.suffix,
            p.phase,
        )

    def config(self, args):
        kw = {"num_warps": 16, "num_stages": 1}
        from schedule import _ir_path, bf_schedule, override

        if self.plan.float_interior:
            orig = floating_window.warmup(*args, **kw, grid=(128, 2))
            assert orig.metadata.shared == 65536
            if os.getenv("PV_DUMP"):
                from pathlib import Path

                Path(os.environ["PV_DUMP"], "float.llir").write_text(orig.asm["llir"])
            kw["ir_override"] = _ir_path(
                bf_schedule(orig.asm["llir"], self.plan.prefix)
            )
            return kw

        orig = kernel.warmup(*args, **kw, grid=(128, 2))
        kw["ir_override"] = override(orig, self.plan.prefix, self.plan.alu_fence)
        return kw

    def launch(self, args, config):
        fn = floating_window if self.plan.float_interior else kernel
        return fn[(128, 2)](*args, **config)


def make(o, name):
    y = torch.empty((8192, 16, 128), device="cuda", dtype=torch.bfloat16)
    b = 512
    bits = torch.empty((131072 // b,), device="cuda", dtype=torch.int8)
    name = resolve(name, o.d["layer"], o.n)
    if name == "bf" and o.n <= 16384:
        width = 512 if o.n == 8192 else 256
        mod = base
        # The first two chunks use online FP16 PV, Q512 then Q256, with no domain pass.
        # Keep its input staging, block count and launch parameters in this comparison.
        v16 = torch.empty_like(o.v, dtype=torch.float16)
        bits.zero_()

        def stage():
            k, v, ks, vs = o.raw
            base._stage_kv_tiles[(16, 2, o.p)](
                k,
                v,
                ks,
                vs,
                o.table,
                o.k,
                v16,
                o.ks,
                o.vs,
                k.shape[0],
                *[x.stride(0) for x in o.raw],
                128,
                True,
                True,
                num_warps=4,
            )

        def main():
            return mod._prefill[(65536 // width, 2, 1)](
                o.q,
                o.k,
                v16,
                o.qs,
                o.ks,
                o.vs,
                v16,
                o.table,
                y,
                y,
                y,
                y,
                y,
                o.p,
                32768,
                32768,
                256,
                256,
                1,
                o.p - 64,
                o.p,
                o.scale,
                width,
                True,
                False,
                3,
                True,
                True,
                128,
                0,
                num_warps=width // 32,
                num_stages=1,
            )
    elif name == "fast":
        import copy

        import short
        from schedule import BfPipeline

        o = copy.copy(o)
        o.vb = torch.empty_like(o.v, dtype=torch.float16)
        impl = BfPipeline(short)

        def stage():
            base._stage_kv_tiles[(16, 2, o.p)](
                *o.raw,
                o.table,
                o.k,
                o.vb,
                o.ks,
                o.vs,
                o.raw[0].shape[0],
                *[x.stride(0) for x in o.raw],
                128,
                True,
                True,
                num_warps=4,
            )
            o.gate[:1].copy_(o.ks.amin().view(1))

        def main():
            k = o.bf(b, False, impl, y, bits, 1)
            o.bf(b, False, base, y, bits, 2)
            return k
    elif name in ("bf", "bfp"):
        from schedule import BfPipeline

        mod = BfPipeline(base) if name == "bfp" else base

        def stage():
            o.stage_cache(True)

        def main():
            k = o.bf(b, False, mod, y, bits, 1)
            o.bf(b, False, base, y, bits, 2)
            return k
    else:
        plan = PLANS[resolve(name, o.d["layer"], o.n)]
        candidate = OnlinePV(o, plan)
        stage = candidate.stage
        args = candidate.args(bits, y)
        kw = candidate.config(args)

        def main():
            k = candidate.launch(args, kw)
            o.bf(512, False, base, y, bits, 2)
            return k

    def run():
        stage()
        return main()

    k = run()
    if name in PLANS:
        for key, field in [("k", o.k), ("v", o.v), ("ks", o.ks), ("vs", o.vs)]:
            assert torch.equal(o.d[key], field.cpu())
        assert torch.equal(o.vb, (o.v.float() * o.vs[:, :, None, :]).bfloat16())
        sv = o.v.sum(-1, dtype=torch.int32)
        expected_sums = sv * 128
        if plan.debias:
            u = torch.arange(128, device=o.v.device) * 5 % 16
            delta = 16 * u - 120
            if plan.phase == 14:
                delta = torch.where((u < 2) | (u >= 14), delta, 14 * u - 105)
            expected_sums -= ((o.v * delta).sum(-1).float() / 1024).round().int()
        assert torch.equal(candidate.sums, expected_sums)
    run()
    rec = {
        "regs": k.n_regs,
        "spills": k.n_spills,
        "shared": k.metadata.shared,
        "ms": [],
        "cubin_sha256": hashlib.sha256(k.asm["cubin"]).hexdigest(),
    }
    if os.getenv("PV_DUMP"):
        from pathlib import Path

        for key, val in k.asm.items():
            if isinstance(val, (str, bytes)):
                Path(os.environ["PV_DUMP"], name + "." + key).write_bytes(
                    val if isinstance(val, bytes) else val.encode()
                )
    graphs = {}
    for tag, fn in [("total", run), ("prep", stage), ("main", main)]:
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
            fn()
        graphs[tag] = g
    return graphs, rec, y, bits, run


def bench(names, n, r, l, repeats=8):
    o = Replay(n, r, l)
    cases = {}
    for name in names:
        cases[name] = make(o, name)
        if os.getenv("PV_VERBOSE"):
            print("compiled", name, list(cases[name][1].values())[:3], flush=True)
    for i in range(4 + repeats):
        for name in names if i % 2 == 0 else names[::-1]:
            gs, rec, *_ = cases[name]
            ms = once(gs["total"])
            if i >= 4:
                rec["ms"].append(ms)
    results = {}
    ref = cases["bf"][2]
    assert torch.equal(ref[list(o.d["positions"])].cpu(), o.d["observed"])
    norm = float(ref.float().square().sum())
    for name, (gs, rec, y, bits, run) in cases.items():
        gs["total"].replay()
        err = float((y.float() - ref.float()).square().sum())
        rec.update(
            median_ms=median(rec["ms"]),
            error_sq=err,
            ref_sq=norm,
            full_vs_bf=math.sqrt(err / norm),
            reruns=int(bits.sum()),
        )
        if not math.isfinite(err):
            raise ValueError(f"non-finite output {name}")
        # Compare every output code. Repeat graph replays to catch scheduling errors.
        physical = resolve(name, l, n)
        same_math = (
            "bf"
            if (
                (physical == "bfp" and n >= 24576)
                or (physical == "fast" and n <= 16384)
            )
            else None
        )
        if physical in PLANS and PLANS[physical].alu_fence:
            expected_plan = PLANS[physical]._replace(alu_fence=False)
            same_math = next(
                (s for s in cases if PLANS.get(resolve(s, l, n)) == expected_plan), None
            )
        if same_math in cases:
            expected = cases[same_math][2]
            rec["mismatch"] = int((expected != y).sum())
            for _ in range(int(os.getenv("PV_STRESS", "3"))):
                gs["total"].replay()
                rec["mismatch"] += int((expected != y).sum())
            if rec["mismatch"]:
                raise RuntimeError(f"{name} differs from {same_math}")
        for tag in ("prep", "main"):
            gs[tag].replay()
            rec[tag] = median(once(gs[tag]) for _ in range(5))
        results[name] = rec
    print(
        json.dumps(
            {"context": n, "rank": r, "layer": l, "metrics": results}, allow_nan=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    assert base._is_t150(torch.device("cuda"))
    assert base.SOURCE_SHA256 == FROZEN_HASH
    torch.set_num_threads(6)
    names = ["bf"] + sys.argv[1].split(",")
    with torch.cuda.stream(torch.cuda.Stream()):
        specs = sys.argv[2:]
        if specs == ["first"]:
            specs = [f"8192,{r},{l}" for l in range(48) for r in range(2)]
        if specs == ["mid"]:
            specs = [f"16384,{r},{l}" for l in range(48) for r in range(2)]
        if specs == ["all"]:
            specs = [
                f"{n},{r},{l}"
                for n in (32768, 24576)
                for l in range(48)
                for r in range(2)
            ]
        for spec in specs:
            bench(
                names,
                *map(int, spec.split(",")),
                repeats=int(os.getenv("PV_REPS", "8")),
            )
