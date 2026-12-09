"""BI-V150 paired and aligned row launches from the 1b41186 handoff."""

import triton
import triton.language as tl
import torch

from ...ops.swiglu.kernels import _swiglu_codes, _swiglu_values


def select_launcher(preactivation, codes):
    if preactivation.shape != (65536, 768) or preactivation.dtype != torch.bfloat16:
        return None
    if preactivation.data_ptr() % 4 == 0 and codes.data_ptr() % 2 == 0:
        return launch_warp_rows
    return launch_paired_rows


@triton.jit
def _swiglu_int8_width384(Preactivation, Codes, Scale):
    col = tl.arange(0, 128)
    for step in tl.range(2, num_stages=1, loop_unroll_factor=1):
        row = tl.program_id(0) + step * tl.num_programs(0)
        base = Preactivation + row * 768 + col
        first = _swiglu_values(base, True, 384)
        second = _swiglu_values(base + 128, True, 384)
        third = _swiglu_values(base + 256, True, 384)
        maximum = tl.maximum(tl.abs(first), tl.maximum(tl.abs(second), tl.abs(third)))
        scale = tl.max(maximum, axis=0) * (1.0 / 127.0)
        dest = Codes + row * 384 + col
        tl.store(dest, _swiglu_codes(first, scale))
        tl.store(dest + 128, _swiglu_codes(second, scale))
        tl.store(dest + 256, _swiglu_codes(third, scale))
        tl.store(Scale + row, scale)


@triton.jit
def _swiglu_word_value(gate_word, up_word, shift: tl.constexpr):
    gate = (gate_word >> shift).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    up = (up_word >> shift).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    return (gate * tl.sigmoid(gate) * up).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _swiglu_load_pair(base):
    gate = tl.load(base)
    up = tl.load(base + 192)
    return _swiglu_word_value(gate, up, 0), _swiglu_word_value(gate, up, 16)


@triton.jit
def _swiglu_store_pair(dest, low, high, scale):
    low = _swiglu_codes(low, scale).to(tl.uint8).to(tl.uint16)
    high = _swiglu_codes(high, scale).to(tl.uint8).to(tl.uint16)
    tl.store(dest, (low | (high << 8)).to(tl.uint16), cache_modifier=".cg")


@triton.jit
def _swiglu_int8_width384_warp_rows(Preactivation, Codes, Scale):
    row = tl.program_id(0) * 2 + tl.arange(0, 2)
    lane = tl.arange(0, 64)
    base = Preactivation.to(tl.pointer_type(tl.uint32)) + row[:, None] * 384 + lane[None, :]
    a0, a1 = _swiglu_load_pair(base)
    b0, b1 = _swiglu_load_pair(base + 64)
    c0, c1 = _swiglu_load_pair(base + 128)
    first = tl.maximum(tl.abs(a0), tl.abs(a1))
    second = tl.maximum(tl.abs(b0), tl.abs(b1))
    third = tl.maximum(tl.abs(c0), tl.abs(c1))
    scale = tl.max(tl.maximum(first, tl.maximum(second, third)), axis=1) * (1.0 / 127.0)
    dest = Codes.to(tl.pointer_type(tl.uint16)) + row[:, None] * 192 + lane[None, :]
    _swiglu_store_pair(dest, a0, a1, scale[:, None])
    _swiglu_store_pair(dest + 64, b0, b1, scale[:, None])
    _swiglu_store_pair(dest + 128, c0, c1, scale[:, None])
    # Write each scale from the warp that reduced that row.
    tl.store(Scale + row[:, None] + lane[None, :], scale[:, None], lane[None, :] == 0)



def launch_warp_rows(preactivation, codes, scale):
    _swiglu_int8_width384_warp_rows[(preactivation.shape[0] // 2,)](
        preactivation, codes, scale, num_warps=2, enable_fp_fusion=False,
    )


def launch_paired_rows(preactivation, codes, scale):
    _swiglu_int8_width384[(preactivation.shape[0] // 2,)](
        preactivation, codes, scale, num_warps=1, enable_fp_fusion=False,
    )
