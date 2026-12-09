"""Enqueue C8's row-complete Fixpipe/SwiGLU bands onto two Ascend streams."""

import ctypes as c
from pathlib import Path

import torch
from c8_fixpipe_runtime import CubeArguments, TailArguments, NativeKernel


class CubeBandArguments(c.Structure):
    _fields_ = CubeArguments._fields_ + [("first_expert", c.c_uint32), ("last_expert", c.c_uint32)]


class VectorBandArguments(c.Structure):
    _fields_ = TailArguments._fields_ + [("groups", c.c_void_p), ("first_expert", c.c_uint32),
                                       ("last_expert", c.c_uint32)]


def enqueue(kernel, args, stream):
    rc = kernel.runtime.rtKernelLaunch(kernel.function, kernel.blocks, c.byref(args), c.sizeof(args),
                                       None, stream.npu_stream)
    assert rc == 0, rc


class C8Pipeline:
    def __init__(self, serial, bands):
        self.serial = serial
        folder = Path("/prefill-fixpipe")
        self.cube = NativeKernel("flagos_c8_fixpipe_band", folder / "c8_fixpipe_band.o", "aic", 24)
        self.vector = NativeKernel("flagos_swiglu_band_32", folder / "swiglu_band.o", "aiv", 48)
        self.bands = bands
        self.side = torch.npu.Stream()
        self.events = {}

    def run(self, x, weight, channels, groups, token_scale):
        packed, gain = self.serial.packed_scales(x, channels)
        key = channels.data_ptr()
        if key not in self.events:
            self.events[key] = [torch.npu.Event() for _ in range(self.bands)], torch.npu.Event()
        ready, done = self.events[key]
        home = torch.npu.current_stream()
        rows = x.size(0)
        cols = channels.size(1)
        hidden = torch.empty((rows, cols), device=x.device, dtype=torch.float16)
        codes = torch.empty((rows, cols // 2), device=x.device, dtype=torch.int8)
        scales = torch.empty(rows, device=x.device, dtype=torch.float32)
        cube = (x.data_ptr(), weight.data_ptr(), packed.data_ptr(), groups.data_ptr(), hidden.data_ptr())
        tail = (hidden.data_ptr(), token_scale.data_ptr(), codes.data_ptr(), scales.data_ptr(),
                rows, gain, groups.data_ptr())
        step = groups.numel() // self.bands
        for i in range(self.bands):
            first, last = i * step, (i + 1) * step
            enqueue(self.cube, CubeBandArguments(*cube, first, last), home)
            ready[i].record(home)
            self.side.wait_event(ready[i])
            enqueue(self.vector, VectorBandArguments(*tail, first, last), self.side)
        done.record(self.side)
        home.wait_event(done)
        return hidden, gain, codes, scales

