"""Launch the 32K Ascend vector comparison with preallocated output tensors."""
import ctypes as c
from functools import lru_cache
from pathlib import Path

import torch
from triton.backends.ascend.driver import NPUUtils


@lru_cache(maxsize=2)
def load(device):
    p = c.c_void_p
    r = c.CDLL("libruntime.so")
    r.rtKernelLaunch.argtypes = [p, c.c_uint32, p, c.c_uint32, p, p]
    r.rtKernelLaunch.restype = c.c_int
    raw = Path("/qkv-native/qkv-native.o").read_bytes()
    module, function, *_ = NPUUtils().load_binary("flagos_qkv_vector32", raw, 0, device, "aiv")
    assert module and function

    def launch(*values):
        args = (p * len(values))(*(x.data_ptr() for x in values))
        status = r.rtKernelLaunch(function, 48, args, c.sizeof(args), None,
                                  torch.npu.current_stream().npu_stream)
        assert status == 0, status

    return launch


def prepare(x, residual, gamma):
    assert x.is_contiguous() and residual.is_contiguous() and gamma.is_contiguous()
    assert x.shape == residual.shape == (32768, 2048) and gamma.shape == (2048,)
    assert x.dtype == residual.dtype == gamma.dtype == torch.bfloat16
    assert x.device == residual.device == gamma.device and x.device.type == "npu"
    codes = torch.empty(x.shape, dtype=torch.int8, device=x.device)
    scales = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    next_residual = torch.empty_like(x)
    load(x.device.index)(x, residual, gamma, codes, scales, next_residual)
    return codes, scales, next_residual
