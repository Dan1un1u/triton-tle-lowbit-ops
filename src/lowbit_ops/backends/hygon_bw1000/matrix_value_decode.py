"""Launch native PV fragment loads from the BW1000 INT8 value-page format."""

import ctypes
import math

import torch
import triton

from lowbit_ops.backends.hygon_bw1000.decode_paged import _merge_columns
from lowbit_ops.backends.hygon_bw1000.prefill_qkv import MatrixKeyPages, MatrixValuePages


def load_matrix_value_decode(path):
    library = ctypes.CDLL(str(path))
    launch = library.bw1000_decode_page_wave
    launch.argtypes = ([ctypes.c_void_p] * 11 + [ctypes.c_int] * 7
                       + [ctypes.c_float, ctypes.c_void_p, ctypes.c_int, ctypes.c_int])
    launch.restype = ctypes.c_int
    return launch


def matrix_value_decode(launch, query, key, value, table, lengths, max_keys, out):
    """Merge two-page FP32 partials after the integer QK and floating PV."""
    if not isinstance(value, MatrixValuePages) or query.codes.shape != (1, 32, 128):
        raise ValueError("The native BW1000 Decode path requires one query and matrix-fragment INT8 V")
    splits = triton.cdiv(max_keys, 128)
    numerator = torch.empty((32, splits, 128), device=out.device, dtype=torch.float32)
    maximum = torch.empty((32, splits), device=out.device, dtype=torch.float32)
    mass = torch.empty_like(maximum)
    tensors = (query.codes, key.codes, value.codes, query.scales, key.scales, value.scales,
               table, lengths, numerator, maximum, mass)
    error = launch(
        *(x.data_ptr() for x in tensors), key.codes.shape[0], max_keys, splits,
        key.codes.stride(0), value.codes.stride(0), key.scales.stride(0), value.scales.stride(0),
        128 ** -.5 * math.log2(math.e), torch.cuda.current_stream(out.device).cuda_stream,
        2, 3 if isinstance(key, MatrixKeyPages) else 2,
    )
    if error:
        raise RuntimeError(f"BW1000 matrix-value Decode launch failed with HIP status {error}")
    _merge_columns[(32, 2)](numerator, maximum, mass, out, splits, triton.next_power_of_2(splits),
                            64, num_warps=4)
    return out
