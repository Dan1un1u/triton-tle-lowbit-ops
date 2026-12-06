"""Measure staged BF16 writeback in the S5000 prefill projection experiment."""

from functools import cache
from pathlib import Path
import ctypes

import torch


@cache
def _launcher():
    library = ctypes.CDLL(str(Path(__file__).with_name("s5000-prefill-vector.so")))
    launch = library.flagos_int8_projection
    launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    launch.restype = ctypes.c_int
    return launch


@cache
def _multiprocessors(device):
    return torch.musa.get_device_properties(device).multi_processor_count


@cache
def _record_use(n, k):
    print(f"S5000_NATIVE_PREFILL_GEMM m=8192 n={n} k={k} epilogue=vector-full swizzle=4 stages=4", flush=True)


def project(activation, weight, activation_scale, weight_scale, output):
    m, k = activation.shape
    n = weight.size(0)
    stream = torch.musa.current_stream(activation.device)
    handle = getattr(stream, "musa_stream", None)
    if handle is None:
        handle = stream.cuda_stream
    status = _launcher()(
        activation.data_ptr(), weight.data_ptr(),
        activation_scale.data_ptr(), weight_scale.data_ptr(), output.data_ptr(),
        m, n, k, _multiprocessors(activation.device), handle, 4, 0,
    )
    if status:
        raise RuntimeError(f"S5000 native prefill GEMM launch failed with status {status}")
    _record_use(n, k)
    return output

