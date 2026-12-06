"""Fuse S5000 INT8 Decode Down with BF16 route rounding and FP32 weighting."""

import ctypes
from functools import cache
from pathlib import Path

import torch


@cache
def _entry():
    library = ctypes.CDLL(str(Path(__file__).with_name("fused_decode_down_lib.so")))
    call = library.flagos_fused_decode_down
    call.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
    call.restype = ctypes.c_int
    return call


def fused_down(codes, weight, scales, weight_scales, sums, ids, weights, out=None, *, variant=5):
    if (codes.device.type != "musa" or codes.shape != (8, 768) or weight.shape != (128,2048,768)
            or codes.dtype != torch.int8 or weight.dtype != torch.int8
            or scales.numel()!=8 or scales.dtype!=torch.float32
            or weight_scales.shape not in ((128,2048),(128,2048,1))
            or weight_scales.dtype not in (torch.float32,torch.bfloat16)
            or sums is None or sums.shape!=(128,2048) or sums.dtype!=torch.int32
            or ids.shape!=(8,) or ids.dtype not in (torch.int32,torch.int64)
            or weights.shape!=(1,8) or weights.dtype!=torch.float32
            or codes.data_ptr()%16 or weight.data_ptr()%16):
        return None
    inputs = (codes,weight,scales,weight_scales,sums,ids,weights)
    if any(x.device != codes.device or not x.is_contiguous() for x in inputs):
        return None
    if out is None:
        out = torch.empty((1,2048),device=codes.device,dtype=torch.bfloat16)
    if out.shape!=(1,2048) or out.dtype!=torch.bfloat16 or not out.is_contiguous() or out.device!=codes.device:
        return None

    stream = torch.musa.current_stream(codes.device)
    handle = getattr(stream,"musa_stream",None)
    if handle is None:
        handle = stream.cuda_stream
    status = _entry()(*(x.data_ptr() for x in (*inputs,out)),ids.element_size(),
                      int(weight_scales.dtype==torch.bfloat16),variant,handle)
    if status:
        raise RuntimeError(f"S5000 fused Down launch returned MUSA status {status}")
    return out

