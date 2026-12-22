"""Standalone AIV writer. Explicit BF16 input, INT8 pages, no changes to K or Q."""
import ctypes
from pathlib import Path

import torch
from triton.backends.ascend.driver import NPUUtils

BINARY = Path(__file__).with_name("write_values.o")


def load(name):
    assert name in ("64_0", "128_0", "256_0", "128_1", "256_1")
    driver = ctypes.CDLL("libruntime.so")
    ptr = ctypes.c_void_p
    driver.rtKernelLaunch.argtypes = [ptr, ctypes.c_uint32, ptr, ctypes.c_uint32, ptr, ptr]
    driver.rtKernelLaunch.restype = ctypes.c_int
    handle = NPUUtils().load_binary("fusion_value_" + name, BINARY.read_bytes(), 0,
                                    torch.npu.current_device(), "aiv")
    assert handle[0] and handle[1]

    def run(v, scale, out):
        assert all(x.is_contiguous() for x in (v, scale, out))
        assert v.dtype == scale.dtype == torch.bfloat16 and out.dtype == torch.int8
        assert v.numel() == 32768 * 256 and scale.shape == (2, 128)
        assert out.shape == (65, 2, 4, 512, 32)
        args = (ptr*3)(v.data_ptr(), scale.data_ptr(), out.data_ptr())
        status = driver.rtKernelLaunch(handle[1], 48, ctypes.byref(args), ctypes.sizeof(args),
                                       None, torch.npu.current_stream().npu_stream)
        assert status == 0, status
    return run
