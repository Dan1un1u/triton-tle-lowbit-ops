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
              BN: tl.constexpr, BK: tl.constexpr, NZ_C0: tl.constexpr):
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
        if NZ_C0:
            stripe = column * (BN // NZ_C0) + tl.arange(0, BN // NZ_C0)
            inner = step * (BK * NZ_C0) + tl.arange(0, BK * NZ_C0)
            physical = packed + expert * (K * N) + stripe[:, None] * (K * NZ_C0) + inner[None, :]
            stripes = tle.load(physical, is_async=True)
            blocks = tl.reshape(stripes, (BN // NZ_C0, BK, NZ_C0))
            b = tl.reshape(tl.permute(blocks, (1, 0, 2)), (BK, BN))
        else:
            b = tle.load(b_pointer + step * (BN * BK), is_async=True)
        total = tl.dot(a, b, total, out_dtype=tl.int32)
    positions = out + row * N + column * BN + tl.broadcast_to(n[None, :], (16, BN))
    tl.store(positions, total, m[:, None] == 0)


def dot(x, packed, experts, bn, bk, buffered, nz_c0=0):
    out = torch.empty((ROWS, GATE_UP), device=x.device, dtype=torch.int32)
    _int8_dot[ROWS, GATE_UP // bn, 1](
        x, packed, experts, out, INPUT, GATE_UP, bn, bk, nz_c0,
        num_warps=4, multibuffer=buffered, enable_fp_fusion=False,
    )
    return out



@triton.jit
def _read_storage(weight, dest, N: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(weight + offset, offset < N, other=0)
    tl.store(dest + offset, value, offset < N)


def native_nz_c0():
    # Detect the installed format: small tensor, unique ordering, all physical bytes.
    import torch_npu

    weight = torch.randint(-128, 128, (2, 64, 64),
                           generator=torch.Generator().manual_seed(1710), dtype=torch.int8)
    torch.npu.config.allow_internal_format = True
    native = torch_npu.npu_format_cast(weight.npu(), 29)
    torch.npu.config.allow_internal_format = False
    assert torch_npu.get_npu_format(native) == 29
    out = torch.empty(weight.numel(), dtype=weight.dtype, device="npu")
    _read_storage[(out.numel() // 1024,)](native, out, out.numel(), 1024)
    raw = out.cpu()
    matches = [c0 for c0 in (16, 32, 64)
               if raw.equal(weight.view(2, 64, 64 // c0, c0).permute(0, 2, 1, 3).reshape(-1))]
    assert len(matches) == 1, (matches, raw[:64].tolist())
    return matches[0]
