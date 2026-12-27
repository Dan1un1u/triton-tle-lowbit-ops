"""Process-local HIP projections. Inputs stay in the existing packed weight layout."""
import ctypes as ct
import hashlib
from pathlib import Path

import torch


def load():
    source=Path("wave_mv.so").resolve(strict=True)
    lib=ct.CDLL(str(source))
    fn=lib.decode_mv
    fn.argtypes=[ct.c_void_p]*6+[ct.c_int]*5+[ct.c_void_p]
    fn.restype=ct.c_int
    return fn, hashlib.sha256(source.read_bytes()).hexdigest()


def launch(fn,mode,x,w,xs,ws,ids,y):
    n,k=w.shape[-2:]
    routed = n==1536
    assert (n,k) in [(5120,2048),(2048,4096),(1536,2048)]
    assert x.shape[0] in ((1,8) if routed else (1,)) and x.shape[1]==k
    if mode>=40:
        from gate_panel import MV_MODE
        assert routed and mode in MV_MODE
    fused=10<=mode<40
    assert x.dtype == (torch.bfloat16 if fused else torch.int8)
    assert w.dtype==torch.int8 and w.ndim==(3 if routed else 2)
    if routed:
        assert w.shape[0]==128 and ids is not None and ids.shape==(8,)
        assert ids.dtype in (torch.int32,torch.int64) and ids.is_contiguous()
        assert ids.device==x.device
    else:
        assert ids is None
    assert ws.dtype==torch.float32 and ws.numel()==w.numel()//k
    if not fused:
        assert xs.dtype==torch.float32 and xs.numel()==x.size(0) and xs.device==x.device
        assert xs.is_contiguous()
    else:
        assert n==2048 and xs is None
    assert y.shape==((8 if routed else 1),n) and y.dtype in (torch.bfloat16,torch.float16)
    assert x.data_ptr()%16==w.data_ptr()%16==0 and x.is_cuda
    assert all(t.is_contiguous() and t.device==x.device for t in (w,x,ws,y))
    err=fn(x.data_ptr(),w.data_ptr(),xs.data_ptr() if xs is not None else None,ws.data_ptr(),
           ids.data_ptr() if ids is not None else None,y.data_ptr(),n,x.size(0),
           int(routed and ids.dtype==torch.int64),int(y.dtype==torch.float16),mode,
           torch.cuda.current_stream(x.device).cuda_stream)
    if err:
        raise RuntimeError(f"GEMV N={n}, mode {mode}, HIP status {err}")
    return y
