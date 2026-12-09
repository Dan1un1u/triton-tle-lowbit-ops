"""Load the tested C8 Fixpipe Prefill subgraph and cache weight-only hardware scales."""

import ctypes as c
from math import ceil, log2
from pathlib import Path

import torch
import torch_npu
from triton.backends.ascend.driver import NPUUtils

class CubeArguments(c.Structure):
    _fields_ = [(name, c.c_void_p) for name in ("x", "weight", "scale", "groups", "output")]


class TailArguments(c.Structure):
    _fields_ = [
        ("x", c.c_void_p), ("row_scale", c.c_void_p), ("codes", c.c_void_p),
        ("output_scale", c.c_void_p), ("rows", c.c_int32), ("inverse_gain", c.c_float),
    ]


class NativeKernel:
    def __init__(self, name, binary, kind, blocks):
        self.blocks = blocks
        self.binary = binary.read_bytes()
        self.runtime = c.CDLL("libruntime.so")
        pointer = c.c_void_p
        self.runtime.rtKernelLaunch.argtypes = [pointer, c.c_uint32, pointer, c.c_uint32, pointer, pointer]
        self.runtime.rtKernelLaunch.restype = c.c_int
        self.module, self.function, *_ = NPUUtils().load_binary(
            name, self.binary, 0, torch.npu.current_device(), kind
        )
        assert self.module and self.function

    def __call__(self, args):
        stream = torch.npu.current_stream().npu_stream
        rc = self.runtime.rtKernelLaunch(self.function, self.blocks, c.byref(args), c.sizeof(args), None, stream)
        assert rc == 0, rc



class C8Fixpipe:
    def __init__(self):
        folder = Path("/prefill-fixpipe")
        self.cube = NativeKernel("flagos_c8_fast_fixpipe", folder / "c8_fast_fixpipe.o", "aic", 24)
        self.tail = NativeKernel("flagos_swiglu_scaled_32", folder / "swiglu_row_scale.o", "aiv", 48)
        self.scale_cache = {}

    def packed_scales(self, x, channels):
        key = channels.data_ptr()
        if key not in self.scale_cache:
            max_weight_scale = float(channels.abs().amax().item())
            max_scaled_dot = 128 * 128 * x.size(1) * max_weight_scale
            gain = float(2 ** max(0, ceil(log2(max(1.0, max_scaled_dot) / 32768.0))))
            packed = torch_npu.npu_trans_quant_param((channels / gain).flatten()).reshape(channels.shape)
            assert packed.dtype in (torch.int64, torch.uint64) and packed.is_contiguous()
            self.scale_cache[key] = channels, packed, gain
        _, packed, gain = self.scale_cache[key]
        return packed, gain

    def projection(self, x, w, channels, groups):
        packed, gain = self.packed_scales(x, channels)
        hidden = torch.empty((x.size(0), channels.size(1)), dtype=torch.float16, device=x.device)
        self.cube(CubeArguments(x.data_ptr(), w.data_ptr(), packed.data_ptr(), groups.data_ptr(), hidden.data_ptr()))
        return hidden, gain

    def quant(self, hidden, row_scale, gain):
        rows, cols = hidden.shape
        assert rows % 32 == 0 and cols == 768
        q = torch.empty((rows, cols // 2), dtype=torch.int8, device=hidden.device)
        s = torch.empty(rows, dtype=torch.float32, device=hidden.device)
        self.tail(TailArguments(hidden.data_ptr(), row_scale.data_ptr(), q.data_ptr(), s.data_ptr(), rows, gain))
        return q, s

