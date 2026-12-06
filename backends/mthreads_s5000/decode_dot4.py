"""Packed S5000 decode projections with exact signed INT8 accumulation."""

from functools import cache
from pathlib import Path
import ctypes

import torch


_VARIANTS = {(5120, 2048): 4, (2048, 4096): 2, (1536, 2048): 4}


@cache
def _entry():
    lib = ctypes.CDLL(str(Path(__file__).with_name("native_decode_dot4.so")))
    call = lib.flagos_s5000_decode_dot4
    call.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 8 + [ctypes.c_void_p]
    call.restype = ctypes.c_int
    return call


def prepare_weight_sums(weight):
    """Prepare the static signed column sums used to undo the byte bias."""
    if (weight.device.type == "musa" and weight.dtype == torch.int8
            and weight.is_contiguous() and weight.data_ptr() % 16 == 0
            and (tuple(weight.shape) in ((5120, 2048), (2048, 4096), (128, 1536, 2048), (128, 2048, 768)))):
        return weight.sum(dim=-1, dtype=torch.int32).contiguous()
    return None


def decode_dot4(activation, weight, activation_scale, weight_scale, weight_sums, dtype, ids=None):
    n, k = weight.shape[-2:]
    variant = _VARIANTS.get((n, k))
    if (weight_sums is None or variant is None or dtype != torch.bfloat16
            or activation.device.type != "musa" or activation.shape != (1, k)
            or activation.dtype != torch.int8 or not activation.is_contiguous()
            or activation.data_ptr() % 16 != 0 or activation_scale.dtype != torch.float32
            or activation_scale.numel() != 1 or not activation_scale.is_contiguous()
            or weight_scale.dtype not in (torch.bfloat16, torch.float32)
            or weight_scale.numel() != weight_sums.numel() or not weight_scale.is_contiguous()):
        return None
    if ids is None:
        if weight.ndim != 2:
            return None
    elif (tuple(weight.shape) != (128, 1536, 2048) or tuple(ids.shape) != (8,)
          or ids.dtype not in (torch.int32, torch.int64) or not ids.is_contiguous()
          or ids.device != activation.device):
        return None
    routes = 1 if ids is None else ids.numel()
    experts = 1 if ids is None else weight.size(0)
    out = torch.empty((routes, n), dtype=dtype, device=activation.device)
    stream = torch.musa.current_stream(activation.device).musa_stream
    status = _entry()(
        activation.data_ptr(), weight.data_ptr(), activation_scale.data_ptr(), weight_scale.data_ptr(),
        None if ids is None else ids.data_ptr(), out.data_ptr(), weight_sums.data_ptr(),
        n, k, experts, routes, 1, 0 if ids is None else ids.element_size(),
        int(weight_scale.dtype == torch.bfloat16), variant, stream,
    )
    if status:
        raise RuntimeError(f"S5000 packed decode projection returned MUSA status {status}")
    return out
