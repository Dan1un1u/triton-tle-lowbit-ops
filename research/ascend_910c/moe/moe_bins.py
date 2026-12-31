"""910C AIV kernels for the 128-expert dropless routing case."""
from __future__ import annotations
import ctypes as c
from hashlib import sha256
from pathlib import Path
import torch
import triton
import triton.language as tl
from c8_fixpipe_runtime import NativeKernel

T, K, E = 32768, 8, 128
G, PITCH = 48, 6400
CACHE = {}
SCALE_PIN = None


def invoke(obj, symbol, blocks, *args):
    key = (obj, symbol, blocks)
    if key not in CACHE:
        base = Path(__file__).parent / "moe_objects"
        if not base.exists():
            base = Path("/columns")
        pins = {k: h for h,k in (r.split() for r in (base / "objects.sha256").read_text().splitlines())}
        unit = "aic" if obj in ("moe_dot","moe_cube","moe_gemv","moe_read") else "aiv"
        kernel = NativeKernel(symbol, base / (obj+".o"), unit, blocks)
        pin = sha256(kernel.binary).hexdigest()
        assert pin == pins[obj+".o"]
        CACHE[key] = (kernel, pin)
    pointers = (c.c_void_p * len(args))(*(v.data_ptr() for v in args))
    CACHE[key][0](pointers)


def bins(ids, inverse=False):
    assert ids.is_contiguous() and ids.dtype == torch.int32 and ids.shape == (T,K)
    def buf(num, dtype=torch.int32):
        return torch.empty(num, dtype=dtype, device=ids.device)
    hist, bucket = buf(G*E*3), buf(G*PITCH)
    order, counts, ends = buf(T*K), buf(E, torch.int64), buf(E, torch.int64)
    rev = buf(T*K if inverse else 8)
    invoke("moe_bins", "moe_bin_local", G, ids, hist, bucket)
    invoke("moe_bins", "moe_bin_inverse" if inverse else "moe_bin_order",
           G, hist, bucket, order, counts, ends, rev)
    return order, counts, ends, rev

def expand(x, rev, scatter=True):
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape == (T,2048)
    y = torch.empty((T*K if scatter else T,2048), device=x.device, dtype=torch.int8)
    scale = torch.empty(T, device=x.device, dtype=torch.float32)
    assert not scatter or (rev.shape == (T*K,) and rev.is_contiguous())
    invoke("moe_expand","moe_expand_scatter" if scatter else "moe_expand_once", G,
           x, rev, y, scale)
    return y, scale

@triton.jit
def _expand_row_scale(values, order, result, BLOCK:tl.constexpr, BANK:tl.constexpr):
    off = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    key = tl.load(order+off)//8
    lanes = tl.arange(0,BANK)
    out = tl.full((BLOCK,),0,tl.float32)
    for i in tl.static_range(32768//BANK):
        segment = tl.load(values+lanes+i*BANK)
        x = key-i*BANK
        selected = tl.gather(segment, tl.minimum(tl.maximum(x,0), BANK-1), axis=0)
        out = tl.where((x>=0) & (x<BANK),selected,out)
    tl.store(result+off,out)


def route_scale(values, order):
    ys = torch.empty(T*K, dtype=torch.float32,device=values.device)
    global SCALE_PIN
    inst = _expand_row_scale[(T*K//1024,)](values,order,ys,1024,16384,num_warps=4,multibuffer=False)
    if SCALE_PIN is None:
        SCALE_PIN = sha256(inst.asm["npubin"]).hexdigest()
    return ys

def direct(x, ids, mark=None, prefix="counts", verify=False, *, with_hist=False):
    assert ids.is_contiguous() and ids.dtype == torch.int32 and ids.shape == (T,K)
    assert x.is_contiguous() and x.dtype == torch.bfloat16 and x.shape == (T,2048)
    assert x.device == ids.device
    hist = torch.empty((G,2,E),dtype=torch.int32,device=ids.device)
    order = torch.empty(T*K,dtype=torch.int32,device=ids.device)
    counts = torch.empty(E,dtype=torch.int64,device=ids.device)
    ends = torch.empty_like(counts)
    q = torch.empty((T*K,2048),dtype=torch.int8,device=ids.device)
    scales = torch.empty(T*K,dtype=torch.float32,device=ids.device)
    assert prefix in ("counts","slots","match")
    invoke("moe_expand","moe_prefix_"+prefix,G,ids,hist)
    if verify:
        other=torch.empty_like(hist)
        invoke("moe_expand","moe_prefix_counts",G,ids,other)
        assert torch.equal(hist,other), (prefix, int((hist!=other).sum()))
    if mark:
        mark("histogram")
    invoke("moe_expand","moe_direct_dispatch",G,x,ids,q,scales,hist,order,counts,ends)
    result=q,order,counts,scales,ends
    return (*result,hist) if with_hist else result
