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
def _correct(x, scale, inv):
    q = x * inv
    return _swiglu_round_codes(tl.fma(tl.fma(-q,scale,x),inv,q))


@triton.jit
def _code_pair(lo, hi, scale):
    # The input has already been rounded to BF16. Keep the original
    # division for extremes, including scales with non-normal reciprocals.
    extreme = (scale < 1.504632769052528e-36) | (scale > 1.329227995784916e36)
    if tl.max(extreme.to(tl.int32), 0) != 0:
        a = _encode(lo, scale[:, None], True)
        b = _encode(hi, scale[:, None], True)
    else:
        inv = tl.inline_asm_elementwise("v_rcp_f32 $0, $1", constraints="=v,v",
                                        args=[scale], dtype=tl.float32, is_pure=True, pack=1)
        a = _correct(lo, scale[:, None], inv[:, None])
        b = _correct(hi, scale[:, None], inv[:, None])
    return a, b


@triton.jit
def _check_codes(X, S, Ref, Codes, H: tl.constexpr):
    i = tl.program_id(0) * H + tl.arange(0,H)
    j = tl.program_id(1) * 128 + tl.arange(0,64)
    rows = i[:,None]*2560 + j[None,:]
    lo = tl.load(X + rows).to(tl.float32)
    hi = tl.load(X + rows + 64).to(tl.float32)
    scale = tl.load(S+i)
    a,b = _code_pair(lo,hi,scale)
    tl.store(Codes + rows,a)
    tl.store(Codes + rows + 64,b)
    tl.store(Ref + rows,_encode(lo,scale[:,None],True))
    tl.store(Ref + rows + 64,_encode(hi,scale[:,None],True))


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
def _square_sum(x, H: tl.constexpr, WIDTH: tl.constexpr):
    # Width-two production reduces a pair per lane followed by the wave
    # tree. In a wider load keep that tree by delaying the extra local sums.
    v = tl.reshape(x*x, (H, 64//WIDTH, WIDTH//2, 2))
    pairs = tl.sum(v, 3)
    high = tl.sum(pairs, 1)
    return tl.sum(high, 1)


@triton.jit
def _dpp16(x):
    # P285. 32 heads, two wave64, 16 adjacent values per thread. The
    # first 2:1 stage is local. The two highest pair bits live in the
    # quad, and the remaining three live in the register number.
    return tl.inline_asm_elementwise(
        asm="""
        v_add_f32 $0, $16, $17
        v_add_f32 $1, $18, $19
        v_add_f32 $2, $20, $21
        v_add_f32 $3, $22, $23
        v_add_f32 $4, $24, $25
        v_add_f32 $5, $26, $27
        v_add_f32 $6, $28, $29
        v_add_f32 $7, $30, $31
        v_add_f32_dpp $8, $0, $0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $9, $1, $1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $10, $2, $2 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $11, $3, $3 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $12, $4, $4 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $13, $5, $5 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $14, $6, $6 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $15, $7, $7 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $0, $8, $8 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $1, $9, $9 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $2, $10, $10 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $3, $11, $11 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $4, $12, $12 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $5, $13, $13 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $6, $14, $14 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32_dpp $7, $15, $15 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
        v_add_f32 $0, $0, $4
        v_add_f32 $1, $1, $5
        v_add_f32 $2, $2, $6
        v_add_f32 $3, $3, $7
        v_add_f32 $0, $0, $2
        v_add_f32 $1, $1, $3
        v_add_f32 $0, $0, $1
        v_mov_b32 $1, $0
        v_mov_b32 $2, $0
        v_mov_b32 $3, $0
        v_mov_b32 $4, $0
        v_mov_b32 $5, $0
        v_mov_b32 $6, $0
        v_mov_b32 $7, $0
        v_mov_b32 $8, $0
        v_mov_b32 $9, $0
        v_mov_b32 $10, $0
        v_mov_b32 $11, $0
        v_mov_b32 $12, $0
        v_mov_b32 $13, $0
        v_mov_b32 $14, $0
        v_mov_b32 $15, $0
        """,
        constraints="=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v",
        args=[x*x],dtype=tl.float32,is_pure=True,pack=16)


@triton.jit
def _tree16(x, H: tl.constexpr, FORM: tl.constexpr):
    # The linked 32-head layout owns SIXTEEN adjacent BF16 values per
    # thread. Preserve local pair sums, then offsets 16,8,4,2,1 in pairs.
    v = tl.reshape(x*x,(H,4,8,2))
    p = tl.sum(v,3)
    if FORM == 0:
        high = tl.sum(p,1)
        mid = tl.sum(tl.reshape(high,(H,2,4)),1)
        low = tl.sum(tl.reshape(mid,(H,2,2)),1)
        return tl.sum(low,1)
    else:
        # Explicitly name each pair, so that a codegen change to how
        # four items are reduced cannot change the order of terms.
        pp = tl.reshape(p,(H,2,2,2,2,2))
        h1 = tl.sum(pp,1)
        h2 = tl.sum(h1,1)
        h3 = tl.sum(h2,1)
        h4 = tl.sum(h3,1)
        return tl.sum(h4,1)


@triton.jit
def _pairs_by_lane(x, H: tl.constexpr, WIDTH: tl.constexpr):
    # In the two-wide reduction the first pair is local, then the XOR
    # sequence 16, 8, 4, 2, 1 on 32 lanes. Map the low offsets to registers.
    a,b = tl.split(tl.reshape(x, (H, 32, 2)))
    pairs = a*a + b*b
    even,odd = tl.split(tl.reshape(pairs, (H, 16, 2)))
    if WIDTH == 4:
        return tl.sum(even,1) + tl.sum(odd,1)
    else:
        x0,x2 = tl.split(tl.reshape(even,(H,8,2)))
        x1,x3 = tl.split(tl.reshape(odd,(H,8,2)))
        r0 = tl.sum(x0,1) + tl.sum(x2,1)
        r1 = tl.sum(x1,1) + tl.sum(x3,1)
        return r0+r1


@triton.jit
def _head_tile(token, group, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
             QE: tl.constexpr, KE: tl.constexpr, ROW: tl.constexpr, PAGES: tl.constexpr,
             KC: tl.constexpr, KT: tl.constexpr, VC: tl.constexpr, VT: tl.constexpr,
             H: tl.constexpr, MAGIC: tl.constexpr, KIND: tl.constexpr):
    head = group + tl.arange(0, H)
    col = tl.arange(0, 64)
    if KIND == 3:
        col = tl.inline_asm_elementwise("v_mov_b32 $0, $1", constraints="=v,v",
                                        args=[col], dtype=tl.int32, is_pure=True, pack=1)
        col = tl.max_contiguous(tl.multiple_of(col, 2), 2)
    start = QKV + token * ROW + head[:, None] * 128 + col[None, :]
    lo = tl.load(start).to(tl.float32)
    hi = tl.load(start + 64).to(tl.float32)
    is_query = (group < 32) if KIND < 0 else (KIND == 0 or KIND >= 3)
    if ((group < 36) if KIND < 0 else (KIND != 2)):
        eps = tl.where(is_query, QE, KE)
        if KIND == 11 or KIND == 12:
            tl.static_assert(H==32)
            left_norm=_dpp16(lo)
            right_norm=_dpp16(hi)
            if KIND==11:
                mean=(tl.max(left_norm,1)+tl.max(right_norm,1))*(1.0/128.0)
            else:
                mean=(left_norm+right_norm)*(1.0/128.0)
        elif KIND == 8:
            mean = (_square_sum(lo,H,16)+_square_sum(hi,H,16)) * (1.0 / 128.0)
        elif KIND == 9 or KIND == 10:
            mean = (_tree16(lo,H,KIND-9)+_tree16(hi,H,KIND-9)) * (1.0 / 128.0)
        elif KIND == 6 or KIND == 7:
            vector: tl.constexpr = 4 if KIND == 6 else 8
            mean = (_pairs_by_lane(lo,H,vector) + _pairs_by_lane(hi,H,vector)) * (1.0 / 128.0)
        elif KIND == 4 or KIND == 5:
            width: tl.constexpr = 4 if KIND == 4 else 8
            mean = (_square_sum(lo,H,width) + _square_sum(hi,H,width)) * (1.0 / 128.0)
        else:
            mean = (tl.sum(lo * lo, 1) + tl.sum(hi * hi, 1)) * (1.0 / 128.0)
        inv = tl.rsqrt(mean + eps)
        wl = tl.where(is_query, tl.load(QW + col), tl.load(KW + col)).to(tl.float32)
        wr = tl.where(is_query, tl.load(QW + col + 64), tl.load(KW + col + 64)).to(tl.float32)
        if KIND == 12:
            left = (lo*inv).to(tl.bfloat16).to(tl.float32)
            right = (hi*inv).to(tl.bfloat16).to(tl.float32)
        else:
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
    if MAGIC == 2:
        q0, q1 = _code_pair(lo, hi, scale)
    else:
        q0 = _encode(lo, scale[:, None], MAGIC)
        q1 = _encode(hi, scale[:, None], MAGIC)
    if is_query:
        row = token * 32 + head
        q = Q + row[:, None] * 128 + col[None, :]
        tl.store(q, q0)
        tl.store(q + 64, q1)
        tl.store(QS + row, scale)
    else:
        slot = tl.load(Slots + token)
        if ((group < 36) if KIND < 0 else (KIND == 1)):
            _write_fragment(K, KS, slot, head - 32, col, q0, q1, scale, PAGES, KC, KT, True)
        else:
            _write_fragment(V, VS, slot, head - 36, col, q0, q1, scale, PAGES, VC, VT, False)


@triton.jit
def _produce(QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
             QE: tl.constexpr, KE: tl.constexpr, ROW: tl.constexpr, PAGES: tl.constexpr,
             KC: tl.constexpr, KT: tl.constexpr, VC: tl.constexpr, VT: tl.constexpr,
             H: tl.constexpr, MAGIC: tl.constexpr, ROWS: tl.constexpr, ORDER: tl.constexpr):
    pid = tl.program_id(0)
    if ORDER == 0:
        token = pid // (40 // H)
        group = pid % (40 // H) * H
        _head_tile(token, group, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
                   QE, KE, ROW, PAGES, KC, KT, VC, VT, H, MAGIC, -1)
    elif ORDER == 1:
        # Control for just changing the order of the same four-head tasks.
        token = tl.where(pid < ROWS*8, pid // 8, pid % ROWS)
        group = tl.where(pid < ROWS*8, pid % 8 * 4, 32 + (pid // ROWS - 8) * 4)
        _head_tile(token, group, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
                   QE, KE, ROW, PAGES, KC, KT, VC, VT, H, MAGIC, -1)
    else:
        # More Q heads share the rotary position, angles and weights. K and V
        # retain a full token each and use their original physical addresses.
        cut: tl.constexpr = ROWS * (32 // H)
        if pid < cut:
            token = pid // (32 // H)
            group = pid % (32 // H) * H
            if ORDER == 3:
                # Preserve the four-head reduction tree. The outer loop is
                # unrolled, so each tile can reuse the same rotary load.
                for u in tl.static_range(H//4):
                    _head_tile(token, group+4*u, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
                               QE, KE, ROW, PAGES, KC, KT, VC, VT, 4, MAGIC, 0)
            elif ORDER >= 5 and ORDER <= 13:
                _head_tile(token, group, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
                           QE, KE, ROW, PAGES, KC, KT, VC, VT, H, MAGIC, ORDER-1)
            elif ORDER == 4:
                # Blind the column offsets to the width analysis, then
                # restore *only* the adjacent two-element guarantee.
                _head_tile(token, group, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
                           QE, KE, ROW, PAGES, KC, KT, VC, VT, H, MAGIC, 3)
            else:
                _head_tile(token, group, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
                           QE, KE, ROW, PAGES, KC, KT, VC, VT, H, MAGIC, 0)
        elif pid < cut + ROWS:
            _head_tile(pid-cut, 32, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
                       QE, KE, ROW, PAGES, KC, KT, VC, VT, 4, MAGIC, 1)
        else:
            _head_tile(pid-cut-ROWS, 36, QKV, QW, KW, Position, Rotary, Slots, Q, QS, K, KS, V, VS,
                       QE, KE, ROW, PAGES, KC, KT, VC, VT, 4, MAGIC, 2)


BATCH = {"planes": (4, 2, 1), "roles": (4, 2, 2),
         "q8": (8, 2, 2), "q16": (16, 2, 2), "q32": (32, 2, 2),
         "q8_w4": (8, 4, 2), "q16_w4": (16, 4, 2), "q32_w4": (32, 4, 2)}
RETAIN = {"q8_tiles": (8, 2, 3), "q16_tiles": (16, 2, 3), "q32_tiles": (32, 2, 3),
          "q8_vec2": (8, 2, 4), "q16_vec2": (16, 2, 4), "q32_vec2": (32, 2, 4)}
TREES = {"q8_pairs": (8, 2, 5), "q16_pairs": (16, 2, 5), "q32_pairs": (32, 2, 5),
         "q16_quads": (16, 2, 6), "q32_quads": (32, 2, 6)}
CORRECT = {"roles_rcp": BATCH["roles"], "q16_rcp": BATCH["q16"], "q32_rcp": BATCH["q32"],
           "q16_vec2_rcp": RETAIN["q16_vec2"], "q32_vec2_rcp": RETAIN["q32_vec2"],
           "q16_quads_rcp": TREES["q16_quads"], "q32_quads_rcp": TREES["q32_quads"],
           "wide16": (32,2,9), "wide16_half": (32,2,10), "wide16_xor": (32,2,11),
           "dpp16": (32,2,12), "dpp16_register": (32,2,13)}
BY_LANE = {"q8_split": (8, 2, 7), "q16_split": (16, 2, 7), "q32_split": (32, 2, 7),
           "q8_zip": (8, 2, 8), "q16_zip": (16, 2, 8), "q32_zip": (32, 2, 8)}
LAYOUTS = {"joint": (4, 2, False), "round": (4, 2, True), "wave": (1, 1, True)}


def produce(qkv, qw, kw, pos, rotary, qe, ke, slots, k, v, method):
    rows = qkv.shape[0]
    varied = BATCH.get(method) or RETAIN.get(method) or TREES.get(method) or CORRECT.get(method) or BY_LANE.get(method)
    if varied:
        assert rows == 8192
        h, warps, order = varied
        magic, tasks = 2 if method in CORRECT else True, 32 // h + 2
    else:
        h, warps, magic = LAYOUTS[method]
        order, tasks = 0, 40 // h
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
    code = _produce[(rows * tasks,)](
        qkv, qw, kw, pos, rotary, slots, q, qs, k.codes, k.scales, v.codes, v.scales,
        qe, ke, qkv.stride(0), k.codes.shape[0], k.codes.stride(0), k.scales.stride(0),
        v.codes.stride(0), v.scales.stride(0), h, magic, rows, order,
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )
    return QuantizedRows(q, qs, 128, 8), code
