"""Fuse Q/K head normalization, rotary, dynamic INT8 query and the physical KV write.

The projection and its BF16 result are unchanged. Q never crosses a kernel
boundary in BF16. K/V are stored only in the physical 64-token matrix pages.
"""

import torch
import triton
import triton.language as tl

from backends.hygon_bw1000.prefill_qkv import (
    MatrixKeyPages, MatrixValuePages, key_fragment_offset, value_fragment_offset,
)
from quant_attention.cache import _round_and_clamp
from quant_attention.tensors import QuantizedRows
from portable.swiglu import _swiglu_round_codes


@triton.jit
def _encode(x, s, MAGIC: tl.constexpr):
    if MAGIC:
        # Keep the correctly rounded division. Only ties-to-even is lowered
        # to a biased binary32 addition (safe for the bounded quotient).
        return _swiglu_round_codes(tl.div_rn(x, s))
    else:
        return _round_and_clamp(x, s, 127.0)


@triton.jit
def _write_fragment(Codes, Scales, slot, head, col, x, y, s,
                    PAGES: tl.constexpr, B: tl.constexpr, S: tl.constexpr, KEY: tl.constexpr):
    valid = (slot >= 0) & (slot < PAGES * 64)
    page = tl.where(valid, slot, 0).to(tl.int64) // 64
    loc = slot % 64
    if KEY:
        left = key_fragment_offset(loc, head[:, None], col[None, :])
        right = key_fragment_offset(loc, head[:, None], col[None, :] + 64)
    else:
        left = value_fragment_offset(loc, head[:, None], col[None, :])
        right = value_fragment_offset(loc, head[:, None], col[None, :] + 64)
    tl.store(Codes + page * B + left, x, valid)
    tl.store(Codes + page * B + right, y, valid)
    tl.store(Scales + page * S + loc * 4 + head, s, valid)


@triton.jit
def _produce(QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
             QE: tl.constexpr, KE: tl.constexpr, ROW: tl.constexpr, PAGES: tl.constexpr,
             KC: tl.constexpr, KT: tl.constexpr, VC: tl.constexpr, VT: tl.constexpr,
             H: tl.constexpr, MAGIC: tl.constexpr):
    # One CTA covers H physical heads. Align boundaries so that Q, K, V
    # branches are uniform and the entire token can run concurrently.
    pid = tl.program_id(0)
    token = pid // (40 // H)
    group = pid % (40 // H) * H
    head = group + tl.arange(0, H)
    col = tl.arange(0, 64)
    start = QKV + token * ROW + head[:, None] * 128 + col[None, :]
    lo = tl.load(start).to(tl.float32)
    hi = tl.load(start + 64).to(tl.float32)
    if group < 36:
        eps = tl.where(group < 32, QE, KE)
        mean = (tl.sum(lo * lo, 1) + tl.sum(hi * hi, 1)) * (1.0 / 128.0)
        inv = tl.rsqrt(mean + eps)
        wl = tl.where(group < 32, tl.load(QW + col), tl.load(KW + col)).to(tl.float32)
        wr = tl.where(group < 32, tl.load(QW + col + 64), tl.load(KW + col + 64)).to(tl.float32)
        left = (lo * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        right = (hi * inv[:, None]).to(tl.bfloat16).to(tl.float32)
        left = (left * wl[None, :]).to(tl.bfloat16).to(tl.float32)
        right = (right * wr[None, :]).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(Position + token).to(tl.int32)
        c = tl.load(Rotary + pos * 128 + col).to(tl.float32)
        s = tl.load(Rotary + pos * 128 + col + 64).to(tl.float32)
        lc = (left * c[None, :]).to(tl.bfloat16).to(tl.float32)
        rs = (right * s[None, :]).to(tl.bfloat16).to(tl.float32)
        rc = (right * c[None, :]).to(tl.bfloat16).to(tl.float32)
        ls = (left * s[None, :]).to(tl.bfloat16).to(tl.float32)
        lo = (lc - rs).to(tl.bfloat16).to(tl.float32)
        hi = (rc + ls).to(tl.bfloat16).to(tl.float32)
    peak = tl.max(tl.maximum(tl.abs(lo), tl.abs(hi)), 1)
    scale = tl.where(peak > 0, peak * (1.0 / 127.0), 1.0)
    q0 = _encode(lo, scale[:, None], MAGIC)
    q1 = _encode(hi, scale[:, None], MAGIC)
    if group < 32:
        row = token * 32 + head
        q = Q + row[:, None] * 128 + col[None, :]
        tl.store(q, q0)
        tl.store(q + 64, q1)
        tl.store(QS + row, scale)
    else:
        slot = tl.load(Slots + token)
        if group < 36:
            _write_fragment(K, KS, slot, head - 32, col, q0, q1, scale, PAGES, KC, KT, True)
        else:
            _write_fragment(V, VS, slot, head - 36, col, q0, q1, scale, PAGES, VC, VT, False)


LAYOUTS = {"joint": (4, 2, False), "round": (4, 2, True), "wave": (1, 1, True)}


def produce(qkv, qw, kw, pos, rotary, qe, ke, slots, k, v, method):
    h, warps, magic = LAYOUTS[method]
    rows = qkv.shape[0]
    assert rows in (1, 8192) and qkv.shape == (rows, 5120) and qkv.stride(1) == 1
    assert qkv.dtype == qw.dtype == kw.dtype == rotary.dtype == torch.bfloat16
    assert qw.shape == kw.shape == (128,) and qw.is_contiguous() and kw.is_contiguous()
    assert pos.numel() == slots.numel() == rows and pos.is_contiguous() and slots.is_contiguous()
    assert rotary.is_contiguous() and rotary.shape[-1] == 128
    assert isinstance(k, MatrixKeyPages) and isinstance(v, MatrixValuePages)
    assert k.codes.shape == v.codes.shape and k.codes.shape[1:] == (64, 4, 128)
    assert k.bits == v.bits == 8 and k.width == v.width == 128
    q = torch.empty((rows, 32, 128), dtype=torch.int8, device=qkv.device)
    qs = torch.empty((rows, 32), dtype=torch.float32, device=qkv.device)
    code = _produce[(rows * (40 // h),)](
        qkv, qw, kw, pos, rotary, slots, q, qs, k.codes, k.scales, v.codes, v.scales,
        qe, ke, qkv.stride(0), k.codes.shape[0], k.codes.stride(0), k.scales.stride(0),
        v.codes.stride(0), v.scales.stride(0), h, magic,
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )
    return QuantizedRows(q, qs, 128, 8), code
