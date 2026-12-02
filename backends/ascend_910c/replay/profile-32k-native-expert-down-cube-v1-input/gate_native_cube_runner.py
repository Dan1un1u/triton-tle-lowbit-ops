"""Use the same registration and launch API as this FlagTree Ascend backend."""

import ctypes as c
from pathlib import Path

import torch
import torch_npu
from triton.backends.ascend.driver import NPUUtils


class NativeCube:
    def __init__(self, root):
        self.rt = c.CDLL("libruntime.so")
        p = c.c_void_p
        self.rt.rtKernelLaunch.argtypes = [p, c.c_uint32, p, c.c_uint32, p, p]
        self.rt.rtKernelLaunch.restype = c.c_int
        self.binary = Path(root, "gate_native_cube.o").read_bytes()
        device = torch.npu.current_device()
        self.variants = {}
        for choice in ("kn", "pipe"):
            name = f"flagos_gate_nz_cube_{choice}"
            mod, fn, *_ = NPUUtils().load_binary(name, self.binary, 0, device, "aic")
            assert mod and fn, ("native registration", name)
            self.variants[choice] = mod, fn

    def __call__(self, choice, x, w, ids):
        assert x.shape == (8,2048) and w.shape == (128,2048,768) and ids.shape == (8,)
        assert x.dtype == w.dtype == torch.int8 and ids.dtype == torch.int32
        assert torch_npu.get_npu_format(w) == 29
        out = torch.empty((8,768),device=x.device,dtype=torch.int32)
        args = (c.c_void_p * 4)(x.data_ptr(), w.data_ptr(), ids.data_ptr(), out.data_ptr())
        rc = self.rt.rtKernelLaunch(self.variants[choice][1],24,args,c.sizeof(args),
                                    None,torch.npu.current_stream().npu_stream)
        assert rc == 0, ("rtKernelLaunch",choice,rc)
        return out

