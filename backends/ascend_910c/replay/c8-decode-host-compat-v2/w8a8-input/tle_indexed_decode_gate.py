"""An INT8 decode gate/up GEMM with one indexed expert and N tile per program."""
import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from decode_gate_up import EXPERTS, GATE_UP, INPUT, ROWS


def pack(weight, bn, bk):
    assert tuple(weight.shape) == (EXPERTS, INPUT, GATE_UP)
    return weight.view(EXPERTS, INPUT // bk, bk, GATE_UP // bn, bn).permute(0, 3, 1, 4, 2).contiguous()


@triton.jit
def _int8_dot(x, packed, experts, out, K: tl.constexpr, N: tl.constexpr,
              BN: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0)
    column = tl.program_id(1)
    expert = tl.load(experts + row).to(tl.int32)
    n = tl.arange(0, BN)
    k = tl.arange(0, BK)
    m = tl.arange(0, 16)
    weight_offset = (expert * (N // BN) + column) * K * BN
    a_pointer = x + row * K + k
    b_pointer = packed + weight_offset + k[:, None] + n[None, :] * BK
    total = tl.full((16, BN), 0, tl.int32)
    for step in range(K // BK):
        a_values = tl.load(a_pointer + step * BK)
        a = tl.broadcast_to(a_values[None, :], (16, BK))
        b = tle.load(b_pointer + step * (BN * BK), is_async=True)
        total = tl.dot(a, b, total, out_dtype=tl.int32)
    positions = out + row * N + column * BN + tl.broadcast_to(n[None, :], (16, BN))
    tl.store(positions, total, m[:, None] == 0)


def dot(x, packed, experts, bn, bk, buffered):
    out = torch.empty((ROWS, GATE_UP), device=x.device, dtype=torch.int32)
    _int8_dot[ROWS, GATE_UP // bn, 1](
        x, packed, experts, out, INPUT, GATE_UP, bn, bk,
        num_warps=4, multibuffer=buffered, enable_fp_fusion=False,
    )
    return out

