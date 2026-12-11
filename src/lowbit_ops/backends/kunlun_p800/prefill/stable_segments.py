"""P800 resident INT8 QK and BF16 PV with FP32 tile statistics."""
import torch
import triton
import triton.language as tl
from split_merge import combine_partial

@triton.jit
def resident_tiles(q, k, v, qs, ks, mask_bank, numer, peak, mass,
                   TOTAL_Q: tl.constexpr, TOTAL_K: tl.constexpr, W: tl.constexpr,
                   FIRST, SPLITS: tl.constexpr, SPLIT_START, LOCAL_K: tl.constexpr,
                   BQ: tl.constexpr, BK: tl.constexpr, TAIL: tl.constexpr,
                   PV_TRANSPOSED: tl.constexpr, PACKED: tl.constexpr):
    h = tl.program_id(1)
    kv = h // 8
    qb = tl.program_id(0)
    seg = tl.program_id(2) + SPLIT_START
    row = qb * BQ
    col = seg * BK
    a = tl.load(tl.make_block_ptr(q + h * TOTAL_Q * 128, (TOTAL_Q, 128), (128, 1),
                                   (FIRST + row, 0), (BQ, 128), (1, 0)))
    b = tl.load(tl.make_block_ptr(k + kv * TOTAL_K * 128, (TOTAL_K, 128), (128, 1),
                                   (col, 0), (BK, 128), (1, 0)))
    qr = tl.arange(0, BQ)
    kr = tl.arange(0, BK)
    q_scale = tl.load(qs + h * TOTAL_Q + FIRST + row + qr)
    k_scale = tl.load(ks + kv * TOTAL_K + col + kr)
    raw = tl.dot(b, tl.trans(a), out_dtype=tl.int32)
    score = (raw.to(tl.float32) * q_scale[None, :]) * k_scale[:, None]
    if TAIL:
        address = mask_bank + (qb * LOCAL_K + tl.program_id(2) + 1) * BK * BQ
    else:
        address = mask_bank
    mask = tl.load(tl.make_block_ptr(address, (BK, BQ), (BQ, 1), (0, 0), (BK, BQ), (1, 0)))
    masked = score + (mask - 1.0) * 10000.0
    anchor = tl.max(masked, axis=0)
    p = tl.exp(masked - anchor[None, :]) * mask
    stat_off = (h * SPLITS + seg) * W + row
    tl.store(peak + stat_off + qr, anchor)
    tl.store(mass + stat_off + qr, tl.sum(p, axis=0))
    vt = tl.load(tl.make_block_ptr(v + kv * 128 * TOTAL_K, (128, TOTAL_K), (TOTAL_K, 1),
                                    (0, col), (128, BK), (1, 0)))
    if PV_TRANSPOSED:
        y = tl.trans(tl.dot(tl.trans(p.to(tl.bfloat16)), tl.trans(vt), out_dtype=tl.float32))
    else:
        y = tl.dot(vt, p.to(tl.bfloat16), out_dtype=tl.float32)
    if PACKED:
        ob = tl.make_block_ptr(numer + h * W * SPLITS * 128, (W, SPLITS * 128),
                              (SPLITS * 128, 1), (row, seg * 128), (BQ, 128), (1, 0))
        tl.store(ob, tl.trans(y))
    else:
        ob = tl.make_block_ptr(numer + (h * SPLITS + seg) * 128 * W, (128, W),
                               (W, 1), (0, row), (128, BQ), (1, 0))
        tl.store(ob, y)

@triton.jit
def finish(numer, weights, out, W: tl.constexpr, FIRST, SPLITS: tl.constexpr,
           D_TILE: tl.constexpr, Q_TILE: tl.constexpr):
    h = tl.program_id(1)
    row = tl.program_id(0) * Q_TILE + tl.arange(0, Q_TILE)
    col = tl.program_id(2) * D_TILE + tl.arange(0, D_TILE)
    pressure = tl.zeros((D_TILE, Q_TILE), tl.float32)
    for s in range(SPLITS):
        slot = h * SPLITS + s
        x = tl.load(numer + slot * 128 * W + col[:, None] * W + row[None, :])
        w = tl.load(weights + slot * W + row)
        pressure += x * w[None, :]
    dst = ((FIRST + row[None, :]) * 32 + h) * 128 + col[:, None]
    tl.store(out + dst, pressure)

@triton.jit
def finish_packed(numer, weights, out, W: tl.constexpr, FIRST, SPLITS: tl.constexpr,
                  PS: tl.constexpr, BD: tl.constexpr):
    h = tl.program_id(1)
    row = tl.program_id(0)
    lane = tl.program_id(2) * BD + tl.arange(0, BD)
    split = tl.arange(0, PS)
    source = h * W + row
    x = tl.load(numer + (source * SPLITS + split[:, None]) * 128 + lane[None, :],
                split[:, None] < SPLITS, 0.0)
    w = tl.load(weights + source * SPLITS + split, split < SPLITS, 0.0)
    y = tl.sum(x * w[:, None], axis=0)
    tl.store(out + ((FIRST + row) * 32 + h) * 128 + lane, y)

def build(q, k, v, qs, ks, bq, bk, win, mode, output=None, packed=False, channel_tile=128):
    heads, nq, width = q.shape
    nk = k.size(1)
    assert heads == 32 and width == 128 and nq % win == nk % bk == win % bq == win % bk == 0
    assert (nk - nq) % bk == 0
    qs = (qs * 160000.0).contiguous()
    vt = v.transpose(1, 2).contiguous()
    split_cap = nk // bk
    y_buffer = torch.empty((heads, split_cap, 128, win), device=q.device, dtype=torch.float32)
    peaks = torch.empty((heads, split_cap, win), device=q.device, dtype=torch.float32)
    masses = torch.empty_like(peaks)
    if output is None:
        output = torch.empty((nq, heads, width), device=q.device, dtype=torch.bfloat16)
    qpos = torch.arange(win, device=q.device).view(win // bq, 1, 1, bq)
    kpos = torch.arange(win, device=q.device).view(1, win // bk, bk, 1)
    mask = (kpos <= qpos).reshape(-1, bk, bq).float()
    mask_bank = torch.cat((torch.ones_like(mask[:1]), mask), dim=0).contiguous()
    options = dict(exp_range="-72:48", isCloseMemoryAsync=True, num_stages=1, enable_fp_fusion=False)
    def call(selection=None, single=False, window_starts=None):
        handles = []
        firsts = (nq - win,) if single else range(0, nq, win)
        if window_starts is not None:
            firsts = window_starts
        for first in firsts:
            left = (nk - nq + first) // bk
            active = left + win // bk
            if selection in (None, "resident"):
                if left:
                    handles.append(resident_tiles[(win // bq, heads, left)](
                        q, k, vt, qs, ks, mask_bank, y_buffer, peaks, masses,
                        nq, nk, win, first, active, 0, win // bk, bq, bk, False, mode, packed, **options))
                handles.append(resident_tiles[(win // bq, heads, win // bk)](
                    q, k, vt, qs, ks, mask_bank, y_buffer, peaks, masses,
                    nq, nk, win, first, active, left, win // bk, bq, bk, True, mode, packed, **options))
            if selection in (None, "merge"):
                peak = peaks.reshape(-1)[:heads * active * win].view(heads, active, win)
                mass = masses.reshape(-1)[:heads * active * win].view_as(peak)
                factor = (peak - peak.amax(dim=1, keepdim=True)).exp()
                weights = (factor / (factor * mass).sum(dim=1, keepdim=True).clamp_min(1.e-20)).contiguous()
                if packed:
                    combine_partial[(win * 128 // 4096, heads)](
                        y_buffer, weights.transpose(1, 2).contiguous(), output, nq, win, first, active, 4096,
                        enable_fp_fusion=False)
                else:
                    finish[(win // 32, heads, 128 // 32)](y_buffer, weights, output, win, first, active, 32, 32,
                                                            enable_fp_fusion=False)
        return handles
    return call, output, (peaks.reshape(-1, win), masses.reshape(-1, win), y_buffer.view(-1,128,win))

