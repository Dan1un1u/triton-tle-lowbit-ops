"""Launch a standalone XPU3 SDNN kernel from a captured Torch stream."""

import ctypes
from pathlib import Path

import torch
from triton.runtime import driver

_RUNTIME = Path("/root/miniconda/envs/python310_torch29_cuda/lib/python3.10/site-packages/torch_xmlir/xre/so/libxpurt.so.2")
_RT = ctypes.CDLL(str(_RUNTIME))
_RT.xpu_launch_config.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
_RT.xpu_launch_config.restype = ctypes.c_int
_RT.xpu_launch_argument_set.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t)
_RT.xpu_launch_argument_set.restype = ctypes.c_int
_RT.xpu_launch_async.argtypes = (ctypes.c_void_p,)
_RT.xpu_launch_async.restype = ctypes.c_int


class SdnnKernel:
    def __init__(self, name, xpubin):
        self.blob = Path(xpubin).read_bytes()
        obj = driver.active.utils.load_binary(name, self.blob, 1, 0)
        self.function = ctypes.c_void_p(obj[1])

    def __call__(self, *args, clusters=12, cores=8):
        stream = driver.active.get_current_stream(torch.cuda.current_device())
        rc = _RT.xpu_launch_config(clusters, cores, stream)
        if rc != 0:
            raise RuntimeError(f"xpu_launch_config returned {rc}")
        offset = 0
        for value in args:
            if isinstance(value, torch.Tensor):
                item = ctypes.c_void_p(value.data_ptr())
            elif isinstance(value, float):
                item = ctypes.c_float(value)
            else:
                item = ctypes.c_int(value)
            size = ctypes.sizeof(item)
            offset = (offset + size - 1) // size * size
            rc = _RT.xpu_launch_argument_set(ctypes.byref(item), size, offset)
            if rc != 0:
                raise RuntimeError(f"xpu_launch_argument_set returned {rc}")
            offset += size
        rc = _RT.xpu_launch_async(self.function)
        if rc != 0:
            raise RuntimeError(f"xpu_launch_async returned {rc}")


def smoke():
    out = torch.full((12, 2, 4), -1, dtype=torch.int32, device="cuda")
    run = SdnnKernel("sdnn_roles", "sdnn_roles.xpubin")
    run(out)
    torch.cuda.synchronize()
    expected = torch.tensor([[[i, j, 42, 0] for j in range(2)] for i in range(12)], dtype=torch.int32)
    actual = out.cpu()
    print("NATIVE_SMOKE", actual.tolist(), flush=True)
    assert torch.equal(actual, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out)
    out.fill_(-1)
    graph.replay()
    assert torch.equal(out.cpu(), expected)
    print("NATIVE_GRAPH_PASS", flush=True)


if __name__ == "__main__":
    smoke()

