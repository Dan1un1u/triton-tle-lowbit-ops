"""S5000 BF16 router projection for single-token Qwen3 Decode."""
import ctypes
from functools import cache, wraps
from pathlib import Path

import torch


@cache
def _projection_entry():
    library = ctypes.CDLL(str(Path(__file__).with_name("s5000_decode_router.so")))
    entry = library.flagos_router_project
    ptr = ctypes.c_void_p
    entry.argtypes = [ptr, ptr, ptr, ctypes.c_int, ptr]
    entry.restype = ctypes.c_int
    return entry


def _project(x, weight):
    stream = torch.musa.current_stream(x.device)
    handle = getattr(stream, "musa_stream", None)
    if handle is None:
        handle = stream.cuda_stream
    output = x.new_empty((1, 128))
    status = _projection_entry()(x.data_ptr(), weight.data_ptr(), output.data_ptr(), 0, handle)
    if status:
        raise RuntimeError(f"S5000 router projection returned MUSA status {status}")
    return output


@cache
def install(count):
    from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod

    official_apply = UnquantizedLinearMethod.apply

    @wraps(official_apply)
    def apply(method, layer, x, bias=None):
        if (bias is None and x.shape == (1, 2048) and x.device.type == "musa"
                and x.dtype == torch.bfloat16 and isinstance(layer, ReplicatedLinear)
                and layer.prefix.endswith(".mlp.gate")):
            weight = layer.weight
            if (weight.shape == (128, 2048) and weight.device == x.device
                    and weight.dtype == x.dtype and x.is_contiguous() and weight.is_contiguous()
                    and (x.data_ptr() | weight.data_ptr()) % 16 == 0):
                output = _project(x, weight)
                count("decode_router_projection", x.shape[0])
                return output
        return official_apply(method, layer, x, bias)

    UnquantizedLinearMethod.apply = apply
