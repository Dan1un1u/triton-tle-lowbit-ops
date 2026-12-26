"""Prefetched FP16 PV for complete causal prefixes. Missing pages use the frozen online kernel."""

import triton
import triton.language as tl
from head import _load_page_tile


@triton.jit
def _visit(
    q, qs, kp, ksp, vp, page, kv, relative, total, mass, row_max, MASK: tl.constexpr
):
    cols = tl.arange(0, 128)
    off = page * 2 + kv
    k = _load_page_tile(kp, off * 16384, 0, 128, 128, 128, 128, False)
    ks = tl.load(ksp + off * 128 + cols)
    s = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32)
    v = _load_page_tile(vp, off * 16384, 0, 128, 128, 1, 128, True)
    score = s * (qs[:, None] * ks[None, :])
    if MASK:
        score = tl.where(cols[None, :] <= relative[:, None], score, -float("inf"))
    next_max = tl.maximum(row_max, tl.max(score, axis=1))
    history = tl.exp2(row_max - next_max)
    w = tl.exp2(score - next_max[:, None])
    mass = mass * history + tl.sum(w, axis=1)
    total = tl.dot(w.to(tl.float16), v, total * history[:, None], out_dtype=tl.float32)
    return total, mass, next_max


@triton.jit
def _prefill(
    qp,
    kp,
    vp,
    qsp,
    ksp,
    vs,
    v2,
    table,
    output,
    partial,
    denom,
    gate,
    flags,
    pages: tl.constexpr,
    key_stride: tl.constexpr,
    value_stride: tl.constexpr,
    ks_stride: tl.constexpr,
    vs_stride: tl.constexpr,
    splits: tl.constexpr,
    first_page: tl.constexpr,
    keys: tl.constexpr,
    scale: tl.constexpr,
    B: tl.constexpr,
    last: tl.constexpr,
    pv: tl.constexpr,
    layout: tl.constexpr,
    dequant: tl.constexpr,
    stage: tl.constexpr,
    width: tl.constexpr,
    mode: tl.constexpr,
):
    # One check for the whole staged page table. When a hole exists,
    # hand the CTA back to the original masked online implementation.
    ok = tl.load(gate) >= 0.0
    tid = tl.program_id(0) * 2 + tl.program_id(1)
    if ok:
        kv = tl.program_id(1)
        rev = 65536 // B - 1 - tl.program_id(0)
        rows = tl.arange(0, B)
        cols = tl.arange(0, 128)
        pos = rev * (B // 8) + rows // 8
        q = _load_page_tile(qp, kv * 65536 * 128, rev * B, 65536, 128, 128, B, False)
        qs = tl.load(qsp + kv * 65536 + rev * B + rows) * scale
        total = tl.zeros((B, 128), tl.float32)
        mass = tl.zeros((B,), tl.float32)
        row_max = tl.full((B,), -float("inf"), tl.float32)
        stop = first_page + rev * (B // 8) // 128
        for page in range(stop):
            total, mass, row_max = _visit(
                q, qs, kp, ksp, vp, page, kv, pos % 128, total, mass, row_max, False
            )
        total, mass, row_max = _visit(
            q, qs, kp, ksp, vp, stop, kv, pos % 128, total, mass, row_max, True
        )
        tl.store(flags + tid, 0)
        dst = pos * 16 + kv * 8 + rows % 8
        tl.store(
            output + dst[:, None] * 128 + cols[None, :],
            total / tl.maximum(mass, 1.0)[:, None],
        )
    else:
        tl.store(flags + tid, 1)
