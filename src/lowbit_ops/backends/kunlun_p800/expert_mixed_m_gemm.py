"""The P800 expert GEMM template with a 64-row tail."""

import triton
import triton.language as tl

from portable.int8_dot import restore_kunlun_int8_units


@triton.jit
def expert_tail_gemm(a, w, sa, sw, out, experts, N: tl.constexpr, K: tl.constexpr,
                     WE: tl.constexpr, WN: tl.constexpr, WK: tl.constexpr, BN: tl.constexpr):
    BM: tl.constexpr = 64
    BK: tl.constexpr = 1024
    mt, nt = tl.program_id(0), tl.program_id(1)
    expert = tl.load(experts + mt)
    rows = mt * BM + tl.arange(0, BM)
    cols = nt * BN + tl.arange(0, BN)
    accum = tl.zeros((BM, BN), tl.int32)
    for offset in range(tl.cdiv(K, BK)):
        if K % BK:
            a_ptr = tl.make_block_ptr(a + mt * BM * K, (BM, K), (K, 1),
                                      (0, offset * BK), (BM, BK), (1, 0))
            w_ptr = tl.make_block_ptr(w + expert * WE + nt * BN * WN, (BN, K), (WN, WK),
                                      (0, offset * BK), (BN, BK), (1, 0))
            lhs = tl.load(a_ptr, boundary_check=(1,), padding_option="zero")
            rhs = tl.load(w_ptr, boundary_check=(1,), padding_option="zero")
        else:
            depth = offset * BK + tl.arange(0, BK)
            lhs = tl.load(a + rows[:, None] * K + depth[None, :])
            rhs = tl.load(w + expert * WE + cols[:, None] * WN + depth[None, :] * WK)
        accum += tl.dot(lhs, tl.trans(rhs), out_dtype=tl.int32)
    scale_a = tl.load(sa + rows).to(tl.float32)
    scale_w = tl.load(sw + expert * N + cols).to(tl.float32)
    if K % BK:
        result = (restore_kunlun_int8_units(accum) * scale_a[:, None]) * scale_w[None, :]
    else:
        result = (accum.to(tl.float32) * scale_a[:, None]) * restore_kunlun_int8_units(scale_w)[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], result)
