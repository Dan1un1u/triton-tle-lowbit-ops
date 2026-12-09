"""Paired S5000 Gate/Up and the existing BF16 SwiGLU quantization contract."""
from functools import cache
from .native import library_path
import ctypes

import torch
import triton
import triton.language as tl

from lowbit_ops.ops.swiglu.kernels import _swiglu_codes, _swiglu_values


@cache
def _entry(packed_weight=False):
    filename = "gate_pair_shared_layout.so" if packed_weight else "gate_pair.so"
    library = ctypes.CDLL(str(library_path(filename)))
    launch = library.flagos_s5000_gate_pair
    launch.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    launch.restype = ctypes.c_int
    return launch


def launch_pairs(codes, weight, act_scale, weight_scale, routes, weight_sums, output,
                 warps, fused, *, packed_weight=False):
    stream = torch.musa.current_stream(codes.device).musa_stream
    status = _entry(packed_weight)(
        codes.data_ptr(), weight.data_ptr(), act_scale.data_ptr(), weight_scale.data_ptr(),
        routes.data_ptr(), weight_sums.data_ptr(), output.data_ptr(), routes.element_size(),
        int(weight_scale.dtype == torch.bfloat16), warps, int(fused), stream,
    )
    if status:
        raise RuntimeError(f"S5000 paired Gate/Up returned MUSA status {status}")
    return output


@triton.jit
def _quantize_bf16_hidden(Hidden, Codes, Scale, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, Block)
    valid = column < Width
    inner = row*Width + column
    value = tl.load(Hidden + inner, valid, other=0).to(tl.float32)
    scale = tl.max(tl.abs(value), axis=0) * (1.0/127.0)
    tl.store(Codes + inner, _swiglu_codes(value, scale), valid)
    tl.store(Scale + row, scale)


def quantize_hidden(hidden, codes, scales):
    rows, width = hidden.shape
    _quantize_bf16_hidden[(rows,)](
        hidden, codes, scales, width, triton.next_power_of_2(width),
        num_warps=8 if (rows, width) == (8, 768) else 4, enable_fp_fusion=False,
    )
    return codes, scales


@triton.jit
def _materialize_swiglu(Preactivation, Hidden, Width: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    column = tl.arange(0, Block)
    valid = column < Width
    value = _swiglu_values(Preactivation + row*Width*2 + column, valid, Width)
    tl.store(Hidden + row*Width + column, value, valid)


def materialize_swiglu(gates, hidden):
    width = hidden.size(1)
    _materialize_swiglu[(hidden.size(0),)](gates, hidden, width, triton.next_power_of_2(width),
                                           enable_fp_fusion=False)
    return hidden


def fused_gate_swiglu(codes, weight, act_scale, weight_scale, weight_sums, routes, dtype,
                       *, packed_weight=False):
    if (codes.device.type != "musa" or codes.shape != (1,2048) or codes.dtype != torch.int8
            or dtype != torch.bfloat16 or weight.shape != (128,1536,2048) or weight.dtype != torch.int8
            or weight_scale.dtype not in (torch.bfloat16,torch.float32)
            or weight_scale.numel() != 128*1536 or act_scale.dtype != torch.float32
            or act_scale.numel() != 1 or routes.shape != (8,)
            or routes.dtype not in (torch.int32,torch.int64)
            or weight_sums is None or weight_sums.shape != (128,1536)
            or weight_sums.dtype != torch.int32 or codes.data_ptr()%16 or weight.data_ptr()%16):
        return None
    if any(t.device != codes.device or not t.is_contiguous() for t in
           (codes,weight,act_scale,weight_scale,weight_sums,routes)):
        return None
    hidden = torch.empty((8,768),device=codes.device,dtype=torch.bfloat16)
    out = torch.empty((8,768),device=codes.device,dtype=torch.int8)
    scales = torch.empty((8,),device=codes.device,dtype=torch.float32)
    launch_pairs(codes, weight, act_scale, weight_scale, routes, weight_sums, hidden, 8, True,
                 packed_weight=packed_weight)
    return quantize_hidden(hidden,out,scales)
