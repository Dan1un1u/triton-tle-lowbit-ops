"""SwiGLU row tiles for the BW1000 TP1 expert width."""

import torch
import triton
import triton.language as tl

from lowbit_ops.ops.swiglu.kernels import _swiglu_round_codes


@triton.jit
def _swiglu_fp16_flat(GateUp, Out, COUNT: tl.constexpr, BLOCK: tl.constexpr, GRID: tl.constexpr):
    column = tl.arange(0, BLOCK)
    for tile in tl.range(tl.program_id(0), tl.cdiv(COUNT, BLOCK), GRID):
        index = tile * BLOCK + column
        # A flat output tile can use every lane at the 768-channel row boundaries.
        offset = index + index // 768 * 768
        gate = tl.load(GateUp + offset, index < COUNT, other=0).to(tl.float32)
        up = tl.load(GateUp + offset + 768, index < COUNT, other=0).to(tl.float32)
        denominator = 1.0 + tl.exp(-gate)
        inverse = tl.inline_asm_elementwise("v_rcp_f32 $0, $1", "=v,v", [denominator],
                                            dtype=tl.float32, is_pure=True, pack=1)
        tl.store(Out + index, gate * up * inverse, index < COUNT)


@triton.jit
def _gated_value(base, valid, WIDTH: tl.constexpr):
    gate = tl.load(base, valid, 0).to(tl.float32)
    up = tl.load(base + WIDTH, valid, 0).to(tl.float32)
    inv = 1.0 / (1.0 + tl.exp(-gate))
    return ((gate * up) * inv).to(base.dtype.element_ty).to(tl.float32)


@triton.jit
def _swiglu_768(GateUp, Out, Scales, ROWS: tl.constexpr, ROW_TILE: tl.constexpr,
                QUANTIZE: tl.constexpr, RECIPROCAL_SCALE: tl.constexpr):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.arange(0, 256)
    valid = row[:, None] < ROWS
    source = GateUp + row[:, None] * 1536 + col[None, :]
    destination = Out + row[:, None] * 768 + col[None, :]
    if QUANTIZE:
        a = _gated_value(source, valid, 768)
        b = _gated_value(source + 256, valid, 768)
        c = _gated_value(source + 512, valid, 768)
        maximum = tl.max(tl.maximum(tl.abs(a), tl.maximum(tl.abs(b), tl.abs(c))), axis=1)
        scale = maximum * (1.0 / 127.0)
        safe = tl.where(scale > 0.0, scale, 1.0)
        if RECIPROCAL_SCALE:
            inverse = 1.0 / safe
            wa = a * inverse[:, None]
            wb = b * inverse[:, None]
            wc = c * inverse[:, None]
            # Correct the quotient before converting it to nearest-even codes.
            wa = tl.fma(tl.fma(-wa, safe[:, None], a), inverse[:, None], wa)
            wb = tl.fma(tl.fma(-wb, safe[:, None], b), inverse[:, None], wb)
            wc = tl.fma(tl.fma(-wc, safe[:, None], c), inverse[:, None], wc)
            qa = _swiglu_round_codes(wa)
            qb = _swiglu_round_codes(wb)
            qc = _swiglu_round_codes(wc)
        else:
            qa = _swiglu_round_codes(tl.div_rn(a, safe[:, None]))
            qb = _swiglu_round_codes(tl.div_rn(b, safe[:, None]))
            qc = _swiglu_round_codes(tl.div_rn(c, safe[:, None]))
        tl.store(destination, qa, valid)
        tl.store(destination + 256, qb, valid)
        tl.store(destination + 512, qc, valid)
        tl.store(Scales + row, scale, row < ROWS)
    else:
        offset = tl.program_id(1) * 256
        tl.store(destination + offset, _gated_value(source + offset, valid, 768), valid)


def swiglu_768(gate_up, *, row_tile, num_warps, quantize, reciprocal_scale=False, out=None):
    """Round to Gate/Up dtype before writing floats or symmetric INT8 output."""
    if (gate_up.ndim != 2 or gate_up.shape[1] != 1536 or not gate_up.is_contiguous()
            or gate_up.dtype not in (torch.float16, torch.bfloat16)):
        raise ValueError("SwiGLU requires contiguous FP16/BF16 Gate/Up [R,1536]")
    rows = gate_up.shape[0]
    dtype = torch.int8 if quantize else gate_up.dtype
    if out is None:
        data = torch.empty((rows, 768), dtype=dtype, device=gate_up.device)
        scales = torch.empty(rows, dtype=torch.float32, device=gate_up.device) if quantize else data
    elif quantize:
        data, scales = out
    else:
        data = scales = out
    if (not quantize and rows == 65536 and gate_up.dtype == data.dtype == torch.float16
            and data.shape == (rows, 768) and data.device == gate_up.device and data.is_contiguous()):
        elements = rows * 768
        tile = 1024
        programs = triton.cdiv(elements, tile)
        _swiglu_fp16_flat[(programs,)](gate_up, data, elements, tile, programs,
                                      num_warps=2, enable_fp_fusion=False)
        return data
    if rows:
        _swiglu_768[(triton.cdiv(rows, row_tile), 1 if quantize else 3)](
            gate_up, data, scales, rows, row_tile, quantize, reciprocal_scale,
            num_warps=num_warps, enable_fp_fusion=False,
        )
    return (data, scales) if quantize else data
