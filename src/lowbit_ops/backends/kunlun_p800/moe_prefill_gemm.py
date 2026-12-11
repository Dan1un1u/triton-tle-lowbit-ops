"""P800 expert GEMM specializations for the W8A8 Prefill path."""

import triton
import triton.language as tl
from portable.int8_dot import restore_kunlun_int8_units


@triton.jit
def expert_prefill_gemm(a, w, sa, sw, out, experts, N: tl.constexpr, K: tl.constexpr,
                        WE: tl.constexpr, WN: tl.constexpr, WK: tl.constexpr,
                        BN: tl.constexpr):
    bm: tl.constexpr = 128
    bk: tl.constexpr = 1024
    mt, nt = tl.program_id(0), tl.program_id(1)
    expert = tl.load(experts + mt)
    rows = mt * bm + tl.arange(0, bm)
    cols = nt * BN + tl.arange(0, BN)
    acc = tl.zeros((bm, BN), tl.int32)
    for offset in range(tl.cdiv(K, bk)):
        if K % bk != 0:
            left_tile = tl.make_block_ptr(a + mt * bm * K, (bm, K), (K, 1),
                                           (0, offset * bk), (bm, bk), (1, 0))
            right_tile = tl.make_block_ptr(w + expert * WE + nt * BN * WN, (BN, K), (WN, WK),
                                            (0, offset * bk), (BN, bk), (1, 0))
            left = tl.load(left_tile, boundary_check=(1,), padding_option="zero")
            right = tl.load(right_tile, boundary_check=(1,), padding_option="zero")
        else:
            depth = offset * bk + tl.arange(0, bk)
            left = tl.load(a + rows[:, None] * K + depth[None, :])
            right = tl.load(w + expert * WE + cols[:, None] * WN + depth[None, :] * WK)
        acc += tl.dot(left, tl.trans(right), out_dtype=tl.int32)
    a_scale = tl.load(sa + rows).to(tl.float32)
    w_scale = tl.load(sw + expert * N + cols).to(tl.float32)
    if K % bk == 0:
        result = (acc.to(tl.float32) * a_scale[:, None]) * restore_kunlun_int8_units(w_scale)[None, :]
    else:
        result = (restore_kunlun_int8_units(acc) * a_scale[:, None]) * w_scale[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], result)

