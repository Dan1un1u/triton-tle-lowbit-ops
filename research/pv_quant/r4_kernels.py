"""BI-V150 Prefill-only SwiGLU, block rotation, A4 packing and routed W4 Down.

The TP shard width is 384. Pack even K in the low nibble, odd K in
the high nibble. The matrix unit sees two signed INT8 dots with INT32
accumulation. The BF16 Gate/Up input is rounded through FP16 as in the study.
"""

from qwen3_int8.int8_gemm import expert_row_tiles
from qwen3_int8.t150_moe import _fill_tile_experts
import torch, triton
import triton.language as tl


@triton.jit
def _from_bf16(
    X,
    SG,
    Q,
    S,
    R: tl.constexpr,
    STEPS: tl.constexpr,
    INV: tl.constexpr,
    FORM: tl.constexpr,
    SIGNED: tl.constexpr,
):
    rid = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, 512)
    idx = rid[:, None] * 768 + col[None, :]
    g = (
        tl.load(X + idx, col[None, :] < 384, 0.0)
        .to(tl.float32)
        .to(tl.float16)
        .to(tl.float32)
    )
    u = (
        tl.load(X + idx + 384, col[None, :] < 384, 0.0)
        .to(tl.float32)
        .to(tl.float16)
        .to(tl.float32)
    )
    if FORM == 0:
        val = g * tl.sigmoid(g) * u
    else:
        val = (g * u) * tl.div_rn(1.0, 1.0 + tl.exp(-g))
    a = val.to(tl.float16).to(tl.float32)
    if SIGNED:
        a = a * tl.load(SG + col, col < 384, 0.0)[None, :]
    for i in tl.static_range(STEPS):
        t = tl.reshape(a, (R * 512 // (2 << i), 2, 1 << i))
        l, h = tl.split(tl.permute(t, (0, 2, 1)))
        a = tl.reshape(tl.permute(tl.join(l + h, l - h), (0, 2, 1)), (R, 512))
    z = a * INV
    peak = tl.max(tl.abs(z), 1)
    s = tl.div_rn(peak, 7.0)
    ratio = tl.div_rn(z, tl.where(s > 0, s, 1.0)[:, None])
    q = (tl.maximum(-8.0, tl.minimum(7.0, ratio)) + 12582912.0).to(
        tl.int32, bitcast=True
    ) - 0x4B400000
    lo, hi = tl.split(tl.reshape(q, (R, 256, 2)))
    p = ((lo & 15) | ((hi & 15) << 4)).to(tl.uint8)
    off = tl.arange(0, 256)
    tl.store(Q + rid[:, None] * 192 + off[None, :], p, off[None, :] < 192)
    tl.store(S + rid, s)


def direct(x, v, sign, rows=2, form=0, warps=4):
    assert x.dtype == torch.bfloat16
    n = x.size(0)
    assert x.shape == (n, 768) and x.is_contiguous() and n % rows == 0
    p = torch.empty(n, 192, dtype=torch.uint8, device=x.device)
    s = torch.empty(n, dtype=torch.float32, device=x.device)
    steps = {"plain": 0, "h64": 6, "h128": 7, "s128": 7}[v]
    _from_bf16[(n // rows,)](
        x,
        sign,
        p,
        s,
        rows,
        steps,
        2.0 ** (-steps / 2),
        form,
        v == "s128",
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return p, s


def relayout(w):
    assert w.dtype == torch.uint8 and w.shape == (128, 32, 3, 64, 64)
    return (
        w.permute(0, 1, 3, 2, 4)
        .contiguous()
        .view(128, 2048, 192)
        .transpose(1, 2)
        .contiguous()
    )


def metadata(counts, rows, bm):
    ends, tiles = expert_row_tiles(counts, block_m=bm)
    max_tiles = min(rows, triton.cdiv(rows, bm) + counts.numel() - 1)
    experts = torch.empty(max_tiles, device=counts.device, dtype=torch.int32)
    _fill_tile_experts[(counts.numel() + 1,)](
        tiles, experts, counts.numel(), max_tiles, num_warps=2
    )
    return ends, tiles, experts, max_tiles


@triton.jit
def _p0down(
    A,
    W,
    SA,
    SW,
    Ends,
    Tiles,
    Experts,
    Routes,
    Y,
    R: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    LAY: tl.constexpr,
    ORDER: tl.constexpr,
    UNROLL: tl.constexpr,
    INTEGER: tl.constexpr,
):
    # Each program handles one expert, one tile of tokens and one output tile.
    p = tl.program_id(0)
    tile = p // (2048 // BN)
    e = tl.load(Experts + tile)
    if e < 128:
        begin = tl.load(Ends + e - 1, e > 0, 0)
        end = tl.load(Ends + e)
        t0 = tl.load(Tiles + e - 1, e > 0, 0)
        if ORDER == 1:
            nt = tl.load(Tiles + e) - t0
            local = p - t0 * (2048 // BN)
            row0 = begin + (local % nt) * BM
            col0 = (local // nt) * BN
        else:
            row0 = begin + (tile - t0) * BM
            col0 = (p % (2048 // BN)) * BN
        m = tl.minimum(row0, R - BM) + tl.arange(0, BM)
        n = col0 + tl.arange(0, BN)
        lane = tl.arange(0, 32)
        acc = tl.zeros((BM, BN), tl.int32)
        for t in tl.range(0, 6, loop_unroll_factor=UNROLL):
            b = t * 32 + lane
            xa = tl.load(A + m[:, None] * 192 + b[None, :]).to(tl.int8)
            ptr = b[None, :] * 2048 + n[:, None]
            xw = tl.load(W + e * (2048 * 192) + ptr).to(tl.int8)
            # Sign extend both halves directly in eight-bit lanes.
            ae = (xa << 4).to(tl.int8) >> 4
            we = (xw << 4).to(tl.int8) >> 4
            acc = tl.dot(ae.to(tl.int8), we.to(tl.int8).T, acc, out_dtype=tl.int32)
            acc = tl.dot(
                (xa >> 4).to(tl.int8), (xw >> 4).to(tl.int8).T, acc, out_dtype=tl.int32
            )
        if INTEGER:
            v = acc
        else:
            sm = tl.load(SA + m)
            sn = tl.load(SW + e * 2048 + n)
            v = acc.to(tl.float32) * sm[:, None] * sn[None, :]
        dest = tl.load(Routes + m)
        tl.store(
            Y + dest[:, None] * 2048 + n[None, :],
            v,
            (m[:, None] >= row0) & (m[:, None] < end),
        )


def down(a, w, s, sw, counts, routes, spec, meta=None, out=None, integer=False):
    lay, bm, bn, warps, stages, order, unroll = spec
    assert lay == 3
    assert (
        a.shape[0] in (8192, 32768, 65536)
        and a.shape[1] == 192
        and w.numel() == 48 * 1024**2
        and w.dtype == torch.uint8
    )
    if meta is None:
        meta = metadata(counts, len(a), bm)
    ends, tiles, experts, mt = meta
    if out is None:
        out = torch.empty(
            (len(a), 2048),
            device=a.device,
            dtype=torch.int32 if integer else torch.float16,
        )
    _p0down[(mt * (2048 // bn),)](
        a,
        w,
        s,
        sw,
        ends,
        tiles,
        experts,
        routes,
        out,
        len(a),
        bm,
        bn,
        lay,
        order,
        unroll,
        integer,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    return out
