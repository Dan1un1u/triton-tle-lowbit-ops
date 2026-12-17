"""T150 grouped attention. Two explicitly different graph boundaries.

serial/parallel/hot/causal/verify: free exact metadata, staged inputs.
full/sample: rebuild all metadata inside every timed graph replay.
Variant keys encode implementation, query rows, singleton page count,
shared group size and number of warps. See CEILING.md for the key.
"""

import json
import math
import sys
from statistics import median

import torch
import triton
import triton.language as tl
from head import (
    Replay,
    _load_page_tile,
    _rank,
    _reduce,
    _scan,
    _score,
    _vsum,
    base,
    head_module,
    once,
    validate,
)


@triton.jit
def serial(
    qp,
    qsp,
    kp,
    ksp,
    vp,
    vsp,
    sums,
    peaks,
    denom,
    order,
    gate,
    bits,
    output,
    scale: tl.constexpr,
    pages: tl.constexpr,
    B: tl.constexpr,
    TOP: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    SINGLE: tl.constexpr,
    HOT: tl.constexpr,
    PREFIX: tl.constexpr,
    ESTIMATE: tl.constexpr,
):
    # Outer index follows head-major BF16 fallback, programs visit long prefixes first.
    rev = 65536 // B - 1 - tl.program_id(0)
    kv = tl.program_id(1)
    head = rev % 8
    start = (rev // 8) * B
    first = (pages - 64) * 128 + start
    tid = (kv * 8 + head) * (8192 // B) + rev // 8
    end = (first + B + 127) // 128
    rows = tl.arange(0, B)
    cols = tl.arange(0, 128)
    q = _load_page_tile(qp, 0, tid * B, 131072, 128, 128, B, False)
    qs = tl.load(qsp + tid * B + rows) * scale
    total = tl.zeros((B, 128), tl.float32)
    rolling_sum = tl.zeros((B,), tl.float32)
    # The tile shares page IDs, while each individual row gets its own group maximum.
    # Only one integer tile is live. Merge it into the FP32 accumulator at group exit.
    # Singleton pages need a dot, but no inner page loop or multi-page accumulation.
    if HOT:
        for g in range(TOP):
            gain = tl.load(peaks + (tid * NG + g) * B + rows)
            correction = tl.load(sums + (tid * NG + g) * 128 + cols)
            dot = tl.broadcast_to(correction[None, :], (B, 128))
            page = tl.load(order + tid * 256 + g)
            offset = page * 2 + kv
            v = _load_page_tile(vp, offset * 16384, 0, 128, 128, 1, 128, True)
            w, t = _score(q, qs, kp, ksp, vsp, page, kv, first, rows, cols)
            rolling_sum += tl.sum(w, axis=1)
            # FP32 spacing is one around 1.5*2^23 - 128. Low byte = RN(t*gain)-128.
            code = tl.fma(t, gain[:, None], 12582784.0).to(tl.int32, bitcast=True).to(tl.int8)
            ci = tl.reshape(tl.permute(tl.reshape(code, (B // 16, 4, 4, 128)), (0, 2, 1, 3)), (B, 128))
            dot = tl.dot(ci, v, dot, out_dtype=tl.int32)
            ri0 = rows // 16 * 16 + rows % 4 * 4 + rows // 4 % 4
            step = tl.load(denom + (tid * NG + g) * B + ri0)
            total = tl.fma(dot.to(tl.float32), step[:, None], total)

    for g in range(TOP if HOT else 0, 1 if SINGLE else TOP + (end - TOP + G - 1) // G):
        lo = tl.where(g < TOP, g, TOP + (g - TOP) * G)
        hi = tl.minimum(end, tl.where(g < TOP, lo + 1, lo + G))
        gain = tl.load(peaks + (tid * NG + g) * B + rows)
        correction = tl.load(sums + (tid * NG + g) * 128 + cols)
        dot = tl.broadcast_to(correction[None, :], (B, 128))
        for j in range(lo, hi):
            page = tl.load(order + tid * 256 + j)
            offset = page * 2 + kv
            v = _load_page_tile(vp, offset * 16384, 0, 128, 128, 1, 128, True)
            if PREFIX:
                # All partly visible pages are in the singleton loop above.
                k = _load_page_tile(kp, offset * 16384, 0, 128, 128, 128, 128, False)
                ks = tl.load(ksp + offset * 128 + cols)
                vs = tl.load(vsp + offset * 128 + cols)
                w = tl.exp2(
                    tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (qs[:, None] * ks[None, :])
                )
                t = w * vs[None, :]
            else:
                w, t = _score(q, qs, kp, ksp, vsp, page, kv, first, rows, cols)
            rolling_sum += tl.sum(w, axis=1)
            # FP32 spacing is one around 1.5*2^23 - 128. Low byte = RN(t*gain)-128.
            rounded = tl.fma(t, gain[:, None], 12582784.0)
            if ESTIMATE:
                rounded = tl.minimum(rounded, 12583039.0)
            code = rounded.to(tl.int32, bitcast=True).to(tl.int8)
            ci = tl.reshape(tl.permute(tl.reshape(code, (B // 16, 4, 4, 128)), (0, 2, 1, 3)), (B, 128))
            dot = tl.dot(ci, v, dot, out_dtype=tl.int32)
        ri0 = rows // 16 * 16 + rows % 4 * 4 + rows // 4 % 4
        step = tl.load(denom + (tid * NG + g) * B + ri0)
        total = tl.fma(dot.to(tl.float32), step[:, None], total)
    ri = rows // 16 * 16 + rows % 4 * 4 + rows // 4 % 4
    dst = (start + ri) * 16 + kv * 8 + head
    mass = tl.reshape(tl.permute(tl.reshape(rolling_sum, (B // 16, 4, 4)), (0, 2, 1)), (B,))
    valid = (mass >= 8.470329472543003e-22) & (mass <= 1.2089258196146292e24)
    ok = (tl.load(gate) <= 65504.0 / 127.0) & (tl.load(gate + 1) >= 0.0) & (tl.load(gate + 2) <= 1024.0)
    bad = (tl.min(valid.to(tl.int32), axis=0) == 0) | (~ok)
    tl.store(bits + tl.program_id(0) * 2 + kv, bad.to(tl.int8))
    tl.store(output + dst[:, None] * 128 + cols[None, :], total / mass[:, None])


@triton.jit
def parallel(
    qp,
    qsp,
    kp,
    ksp,
    vp,
    vsp,
    sums,
    peaks,
    denom,
    order,
    gate,
    bits,
    output,
    scale: tl.constexpr,
    pages: tl.constexpr,
    B: tl.constexpr,
    TOP: tl.constexpr,
    G: tl.constexpr,
    NG: tl.constexpr,
    partial,
    massbuf,
):
    # Outer index follows head-major BF16 fallback, programs visit long prefixes first.
    rev = 65536 // B - 1 - tl.program_id(0)
    kv = tl.program_id(1)
    head = rev % 8
    start = (rev // 8) * B
    first = (pages - 64) * 128 + start
    tid = (kv * 8 + head) * (8192 // B) + rev // 8
    end = (first + B + 127) // 128
    rows = tl.arange(0, B)
    cols = tl.arange(0, 128)
    q = _load_page_tile(qp, 0, tid * B, 131072, 128, 128, B, False)
    qs = tl.load(qsp + tid * B + rows) * scale
    g = tl.program_id(2)
    lo = tl.where(g < TOP, g, TOP + (g - TOP) * G)
    hi = tl.minimum(end, tl.where(g < TOP, lo + 1, lo + G))
    gain = tl.load(peaks + (tid * NG + g) * B + rows)
    correction = tl.load(sums + (tid * NG + g) * 128 + cols)
    dot = tl.broadcast_to(correction[None, :], (B, 128))
    rolling_sum = tl.zeros((B,), tl.float32)
    for j in range(lo, hi):
        page = tl.load(order + tid * 256 + j)
        offset = page * 2 + kv
        v = _load_page_tile(vp, offset * 16384, 0, 128, 128, 1, 128, True)
        w, t = _score(q, qs, kp, ksp, vsp, page, kv, first, rows, cols)
        rolling_sum += tl.sum(w, axis=1)
        code = tl.fma(t, gain[:, None], 12582784.0).to(tl.int32, bitcast=True).to(tl.int8)
        ci = tl.reshape(tl.permute(tl.reshape(code, (B // 16, 4, 4, 128)), (0, 2, 1, 3)), (B, 128))
        dot = tl.dot(ci, v, dot, out_dtype=tl.int32)
    off = (tid * NG + g) * B + rows
    tl.store(partial + off[:, None] * 128 + cols[None, :], dot)
    tl.store(massbuf + off, rolling_sum)


@triton.jit
def finish(partial, massbuf, step, output, gate, bits, B: tl.constexpr, NG: tl.constexpr, R: tl.constexpr):
    tid = tl.program_id(0)
    rows = tl.program_id(1) * R + tl.arange(0, R)
    cols = tl.arange(0, 128)
    ri = rows // 16 * 16 + rows % 4 * 4 + rows // 4 % 4
    total = tl.zeros((R, 128), tl.float32)
    mass = tl.zeros((R,), tl.float32)
    for g in range(NG):
        off = (tid * NG + g) * B
        dot = tl.load(partial + (off + rows[:, None]) * 128 + cols[None, :])
        scale = tl.load(step + off + ri)
        mass += tl.load(massbuf + off + ri)
        total = tl.fma(dot.to(tl.float32), scale[:, None], total)
    hd = tid // (8192 // B)
    start = tid * B % 8192
    dst = (start + ri) * 16 + hd
    valid = (mass >= 8.470329472543003e-22) & (mass <= 1.2089258196146292e24)
    ok = (tl.load(gate) <= 65504.0 / 127.0) & (tl.load(gate + 1) >= 0.0) & (tl.load(gate + 2) <= 1024.0)
    bad = (tl.min(valid.to(tl.int32), axis=0) == 0) | (~ok)
    if bad:
        rev = start // B * 8 + hd % 8
        tl.store(bits + (65536 // B - 1 - rev) * 2 + hd // 8, 1)
    tl.store(output + dst[:, None] * 128 + cols[None, :], total / mass[:, None])


@triton.jit
def _metadata(
    order,
    peak,
    sums,
    gains,
    steps,
    bias,
    P: tl.constexpr,
    NG: tl.constexpr,
    TOP: tl.constexpr,
    G: tl.constexpr,
):
    tid = tl.program_id(0)
    g = tl.program_id(1)
    kv = tid // 128
    end = P - 64 + (tid % 16 + 1) * 4
    lo = tl.where(g < TOP, g, TOP + (g - TOP) * G)
    hi = tl.minimum(end, tl.where(g < TOP, lo + 1, lo + G))
    idx = lo + tl.arange(0, G)
    ids = tl.load(order + tid * 256 + idx, idx < hi, 0)
    rows = tl.arange(0, 512)
    cols = tl.arange(0, 128)
    ps = tl.load(peak + (tid * 256 + ids[:, None]) * 512 + rows[None, :], idx[:, None] < hi, 0.0)
    m = tl.maximum(tl.max(ps, axis=0), 1.0e-30)
    vs = tl.load(sums + (ids[:, None] * 2 + kv) * 128 + cols[None, :], idx[:, None] < hi, 0)
    tl.store(gains + (tid * NG + g) * 512 + rows, 255.0 / m)
    tl.store(steps + (tid * NG + g) * 512 + rows, m * (1.0 / 255.0))
    tl.store(bias + (tid * NG + g) * 128 + cols, tl.sum(vs, axis=0))


def prep(o):
    o.stage_cache(False)
    # Include the BF16 fallback layout on every replay.
    k, v, ks, vs = o.raw
    base._stage_kv_tiles[(16, 2, o.p)](
        k,
        v,
        ks,
        vs,
        o.table,
        o.k,
        o.vb,
        o.ks,
        o.vs,
        o.p,
        *[t.stride(0) for t in o.raw],
        128,
        True,
        True,
        num_warps=4,
    )
    o.transpose()


@triton.jit
def _probe(qp, qsp, kp, ksp, vsp, out, scale: tl.constexpr, P: tl.constexpr):
    tid = tl.program_id(0)
    kv = tid // 128
    block = tl.program_id(1)
    rows = tl.arange(0, 32) * 16 + 15
    cols = tl.arange(0, 128)
    q = _load_page_tile(qp, 0, tid * 32, 8192, 128, 128, 32, False)
    qs = tl.load(qsp + tid * 32 + tl.arange(0, 32)) * scale
    first = (P - 64) * 128 + tid % 16 * 512
    for page in range(block * 8, block * 8 + 8):
        peak = tl.zeros((32,), tl.float32)
        if page * 128 < first + 512:
            _w, t = _score(q, qs, kp, ksp, vsp, page, kv, first, rows, cols)
            peak = tl.max(t, axis=1)
        tl.store(out + (tid * 256 + page) * 32 + tl.arange(0, 32), peak)


@triton.jit
def _probe_rank(peaks, scores, P: tl.constexpr):
    tid = tl.program_id(0)
    idx = tl.arange(0, 256)
    x = tl.load(peaks + (tid * 256 + idx[:, None]) * 32 + tl.arange(0, 32)[None, :])
    rel = x / tl.maximum(tl.max(x, axis=0), 1.0e-30)[None, :]
    v = tl.max(rel, axis=1)
    start = P - 64 + (tid % 16) * 4
    v = tl.where(idx < start, v, tl.where(idx < start + 4, v + 2.0, -1.0))
    tl.store(scores + tid * 256 + idx, v)


@triton.jit
def _probe_groups(
    qp,
    qsp,
    kp,
    ksp,
    vsp,
    order,
    sums,
    gains,
    steps,
    bias,
    scale: tl.constexpr,
    P: tl.constexpr,
    NG: tl.constexpr,
    TOP: tl.constexpr,
    G: tl.constexpr,
    N: tl.constexpr,
    MARGIN: tl.constexpr,
):
    tid = tl.program_id(0)
    g = tl.program_id(1)
    kv = tid // 128
    first = (P - 64) * 128 + tid % 16 * 512
    end = first // 128 + 4
    lo = tl.where(g < TOP, g, TOP + (g - TOP) * G)
    hi = tl.minimum(end, tl.where(g < TOP, lo + 1, lo + G))
    rows = tl.arange(0, 512)
    cols = tl.arange(0, 128)
    q = _load_page_tile(qp, 0, tid * 512, 131072, 128, 128, 512, False)
    qs = tl.load(qsp + tid * 512 + rows) * scale
    peak = tl.zeros((512,), tl.float32)
    for j in range(lo, tl.minimum(hi, lo + N)):
        page = tl.load(order + tid * 256 + j)
        _w, t = _score(q, qs, kp, ksp, vsp, page, kv, first, rows, cols)
        peak = tl.maximum(peak, tl.max(t, axis=1))
    m = tl.maximum(peak, 1.0e-30) * tl.where(g < TOP, 1.0, MARGIN)
    idx = lo + tl.arange(0, G)
    ids = tl.load(order + tid * 256 + idx, idx < hi, 0)
    vs = tl.load(sums + (ids[:, None] * 2 + kv) * 128 + cols[None, :], idx[:, None] < hi, 0)
    tl.store(gains + (tid * NG + g) * 512 + rows, 255.0 / m)
    tl.store(steps + (tid * NG + g) * 512 + rows, m * (1.0 / 255.0))
    tl.store(bias + (tid * NG + g) * 128 + cols, tl.sum(vs, axis=0))


class Plan:
    def __init__(self, obj, b, causal_first=False):
        self.causal_first = causal_first
        self.b = b
        self.m = m = 131072 // b
        self.mod = head_module(b)
        self.peaks = torch.empty((m, 256, b), device="cuda")
        self.scores = torch.empty((m, 256), device="cuda")
        self.ids = torch.empty((m, 256), device="cuda", dtype=torch.int32)
        self.natural = False
        self.sums = torch.empty((obj.p, 2, 128), device="cuda", dtype=torch.int32)
        self.obj = obj
        self.make()

    def make(self):
        o = self.obj
        _vsum[(o.p * 8,)](o.v, self.sums, num_warps=4)
        _scan[(256, 8)](
            o.qh,
            o.sh,
            o.k,
            o.ks,
            o.vs,
            self.peaks,
            self.peaks,
            o.scale,
            o.p,
            512,
            32,
            self.b,
            1,
            num_warps=16,
            num_stages=1,
        )
        _reduce[(self.m,)](
            self.peaks,
            self.peaks,
            self.scores,
            self.peaks,
            o.p,
            self.b,
            1,
            num_warps=min(16, max(4, self.b // 16)),
        )
        if self.causal_first:
            assert self.b == 512
            j = torch.arange(256, device="cuda")[None, :]
            first = (o.p - 64) + torch.arange(self.m, device="cuda")[:, None] % 16 * 4
            self.scores += 2.0 * ((j >= first) & (j < first + 4)).float()
        _rank[(self.m, 16)](self.scores, self.ids, num_warps=4)

    def meta(self, top, span):
        # For full/sample these are destination buffers only. Their entire
        # contents are overwritten by _metadata or _probe_groups in the graph.
        o = self.obj
        ng = top + (256 - top + span - 1) // span
        r = torch.arange(256, device="cuda")
        tags = torch.where(r < top, r, top + (r - top) // span)
        order = self.ids.long()
        grouped = torch.zeros((self.m, ng, self.b), device="cuda")
        ordered = self.peaks.gather(1, order[..., None].expand_as(self.peaks))
        grouped.scatter_reduce_(1, tags[None, :, None].expand_as(ordered), ordered, "amax")
        step = grouped.clamp_min(1.0e-30) / 255.0
        # All causal pages count towards zero correction, even for masked columns.
        kv = torch.arange(self.m, device="cuda")[:, None] // (self.m // 2)
        valid = self.scores.gather(1, order) >= 0
        values = self.sums[order.clamp_max(o.p - 1), kv] * valid[..., None]
        bias = torch.zeros((self.m, ng, 128), device="cuda", dtype=torch.int32)
        bias.scatter_add_(1, tags[None, :, None].expand_as(values), values)
        return step.reciprocal(), bias, step


def newcase(o, name, plans):
    b, top, span, warps = [int(j) for j in name.lstrip("bcfgphst").split("_")]
    y = torch.empty((8192, 16, 128), device="cuda", dtype=torch.bfloat16)
    bits = torch.empty((131072 // b,), device="cuda", dtype=torch.int8)
    if name.startswith("b"):

        def call():
            if name[1] == "f":
                o.stage_cache(True)
            kernel = o.bf(b, False, base, y, bits, 1)
            o.bf(b, False, base, y, bits, 2)
            return kernel

        plan = None
    else:
        plan = plans[(b, name[0] in "cfst")]
        assert not plan.causal_first or top >= 4
        probes = 1 if name[0] == "s" else 4
        margin = 4.0 if probes == 1 else 2.0
        gain, bias, step = plan.meta(top, span)
        ng = step.shape[1]
        if name.startswith("p"):
            partial = torch.empty((ng, 131072, 128), device="cuda", dtype=torch.int32)
            massbuf = torch.empty((ng, 131072), device="cuda")

        def call():
            if name[0] in "st":
                prep(o)
                _vsum[(o.p * 8,)](o.v, plan.sums, num_warps=4)
                # Pack before the dot. Direct strided row selection failed the
                # independent page-order check. Both packs belong in the graph.
                _probe[(256, 32)](
                    o.qh.view(-1, 16, 128)[:, 15].contiguous(),
                    o.sh.view(-1, 16)[:, 15].contiguous(),
                    o.k,
                    o.ks,
                    o.vs,
                    plan.peaks,
                    o.scale,
                    o.p,
                    num_warps=4,
                    num_stages=1,
                )
                _probe_rank[(256,)](plan.peaks, plan.scores, o.p, num_warps=4)
                _rank[(256, 16)](plan.scores, plan.ids, num_warps=4)
                _probe_groups[(256, ng)](
                    o.qh,
                    o.sh,
                    o.k,
                    o.ks,
                    o.vs,
                    plan.ids,
                    plan.sums,
                    gain,
                    step,
                    bias,
                    o.scale,
                    o.p,
                    ng,
                    top,
                    span,
                    probes,
                    margin,
                    num_warps=16,
                    num_stages=1,
                )
            if name.startswith("f"):
                assert b == 512
                prep(o)
                plan.make()
                _metadata[(plan.m, ng)](
                    plan.ids, plan.peaks, plan.sums, gain, step, bias, o.p, ng, top, span, num_warps=8
                )
            if name.startswith("p"):
                bits.zero_()
                kernel = parallel[(65536 // b, 2, ng)](
                    o.qh,
                    o.sh,
                    o.k,
                    o.ks,
                    o.v,
                    o.vs,
                    bias,
                    gain,
                    step,
                    plan.ids,
                    o.gate,
                    bits,
                    y,
                    o.scale,
                    o.p,
                    b,
                    top,
                    span,
                    ng,
                    partial,
                    massbuf,
                    num_warps=warps,
                    num_stages=1,
                )
                finish[(131072 // b, b // 32)](
                    partial, massbuf, step, y, o.gate, bits, b, ng, 32, num_warps=4, num_stages=2
                )
            else:
                kernel = serial[(65536 // b, 2)](
                    o.qh,
                    o.sh,
                    o.k,
                    o.ks,
                    o.v,
                    o.vs,
                    bias,
                    gain,
                    step,
                    plan.ids,
                    o.gate,
                    bits,
                    y,
                    o.scale,
                    o.p,
                    b,
                    top,
                    span,
                    ng,
                    ng == 1,
                    name[0] in "hcfst",
                    plan.causal_first,
                    name[0] in "st",
                    num_warps=warps,
                    num_stages=1,
                )
            o.bf(b, True, plan.mod, y, bits, 2)
            return kernel

    k = call()
    call()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
        call()
    rec = {
        "regs": k.n_regs,
        "spills": k.n_spills,
        "shared": k.metadata.shared,
        "ms": [],
        "ir": [l.strip()[:270] for l in k.asm.get("ttgir", "").splitlines() if "tt.dot " in l][:4],
    }
    return g, rec, y, bits, call, plan


def run(names, n, r, l, repeats=12):
    o = Replay(n, r, l)
    plans = {
        key: Plan(o, *key)
        for key in sorted(
            {(int(name[1:].split("_")[0]), name[0] in "cfst") for name in names if name[0] != "b"}
        )
    }
    cases = {name: newcase(o, name, plans) for name in names}
    for i in range(4 + repeats):
        for name in list(cases) if i % 2 == 0 else list(reversed(cases)):
            g, rec, *_ = cases[name]
            dt = once(g)
            if i >= 4:
                rec["ms"].append(dt)
    results = {}
    ref = cases[names[0]][2]
    assert torch.equal(ref[list(o.d["positions"])].cpu(), o.d["observed"])
    for name, (g, rec, y, bits, call, plan) in cases.items():
        # Rebuild any shared scratch metadata for this variant outside timing.
        g.replay()
        err = float((y.float() - ref.float()).square().sum())
        norm = float(ref.float().square().sum())
        rec.update(
            median_ms=median(rec["ms"]),
            error_sq=err,
            ref_sq=norm,
            full_vs_bf=math.sqrt(err / norm),
            reruns=int(bits.sum()),
        )
        assert rec["reruns"] == 0 and math.isfinite(err)
        if plan:
            validate(o, name, y, rec, {"attention": plan})
        results[name] = rec
    print(json.dumps({"context": n, "rank": r, "layer": l, "metrics": results}, allow_nan=False), flush=True)


if __name__ == "__main__":
    assert base._is_t150(torch.device("cuda"))
    torch.set_num_threads(6)
    suites = {
        "serial": [
            "g256_16_8_16",
            "g128_64_2_8",
            "g512_0_256_16",
            "g512_0_64_16",
            "g512_16_8_16",
            "g256_0_64_16",
        ]
    }
    suites["parallel"] = [
        "g512_0_64_16",
        "p512_0_64_16",
        "g512_4_32_16",
        "p512_4_32_16",
        "g512_8_32_16",
        "g512_16_16_16",
    ]
    suites["hot"] = [
        "g512_8_32_16",
        "h512_8_32_16",
        "h512_16_32_16",
        "h512_16_16_16",
        "h512_32_16_16",
        "h512_64_8_16",
    ]
    suites["causal"] = [
        "h512_8_32_16",
        "c512_8_32_16",
        "c512_12_32_16",
        "c512_16_32_16",
        "c512_24_16_16",
        "c512_32_8_16",
    ]
    suites["verify"] = ["c512_16_32_16", "c512_16_16_16", "c512_32_16_16", "c512_64_4_16"]
    suites["full"] = ["f512_16_16_16", "f512_64_4_16"]
    suites["sample"] = ["f512_16_16_16", "s512_16_16_16", "t512_16_16_16"]
    with torch.cuda.stream(torch.cuda.Stream()):
        for spec in sys.argv[2:]:
            run(
                [
                    "bf512_0_0_16" if sys.argv[1] in ("full", "sample") else "b512_0_0_16",
                    *suites[sys.argv[1]],
                ],
                *map(int, spec.split(",")),
            )
