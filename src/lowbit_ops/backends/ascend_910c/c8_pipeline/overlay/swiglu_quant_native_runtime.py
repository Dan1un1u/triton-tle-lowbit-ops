"""Launch the AIV SwiGLU and quantization tail on a contiguous FP16 GEMM output."""

import ctypes as c
from functools import lru_cache
from pathlib import Path

import torch
from triton.backends.ascend.driver import NPUUtils


class Arguments(c.Structure):
    _fields_ = [
        ("input", c.c_void_p), ("codes", c.c_void_p), ("scale", c.c_void_p),
        ("rows", c.c_int32), ("padding", c.c_int32),
    ]


@lru_cache(maxsize=2)
def load(binary, device):
    runtime = c.CDLL("libruntime.so")
    pointer = c.c_void_p
    runtime.rtKernelLaunch.argtypes = [pointer, c.c_uint32, pointer, c.c_uint32, pointer, pointer]
    runtime.rtKernelLaunch.restype = c.c_int
    module, function, *_ = NPUUtils().load_binary("flagos_swiglu_quant_16", binary, 0, device, "aiv")
    assert module and function
    return runtime, module, function


class NativeSwiGLU:
    def __init__(self, path, *, tile_rows=16):
        assert tile_rows in (16, 32)
        self.tile_rows = tile_rows
        self.binary = Path(path).read_bytes()
        self.runtime, self.module, self.function = load(self.binary, torch.npu.current_device())

    def __call__(self, x):
        assert x.ndim == 2 and x.shape[1] == 768 and x.dtype == torch.float16 and x.is_contiguous()
        assert x.device.type == "npu" and x.shape[0] % self.tile_rows == 0
        rows = x.shape[0]
        codes = torch.empty((rows, 384), dtype=torch.int8, device=x.device)
        scale = torch.empty(rows, dtype=torch.float32, device=x.device)
        if rows:
            args = Arguments(x.data_ptr(), codes.data_ptr(), scale.data_ptr(), rows, 0)
            rc = self.runtime.rtKernelLaunch(self.function, min(rows // self.tile_rows, 48), c.byref(args),
                                             c.sizeof(args), None, torch.npu.current_stream().npu_stream)
            assert rc == 0, rc
        return codes, scale
