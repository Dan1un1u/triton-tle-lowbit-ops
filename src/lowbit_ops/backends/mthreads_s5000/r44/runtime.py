"""S5000 guarded, affine low-bit history PV. No changes to the physical KV cache."""
import ctypes
import math
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from backends.mthreads_s5000 import native_prefill_experiment as frozen


@triton.jit
def _page_stats(V, VS, TABLE, PART, VSTR: tl.constexpr, SSTR: tl.constexpr,
                C: tl.constexpr):
    # 124 complete, causal pages from the first chunk. The first 256 tokens
    # are omitted from calibration to limit the impact of sink outliers.
    page = tl.program_id(0) // 4
    head = tl.program_id(0) % 4
    col = tl.program_id(1) * C + tl.arange(0, C)
    token = tl.arange(0,64)
    src = tl.load(TABLE+page+4)
    vc = tl.load(V + src*VSTR + head*8192 + col[:,None]*64 + token[None,:])
    vs = tl.load(VS + src*SSTR + head + token*4)
    x = vc.to(tl.float32)*vs[None,:]
    dst = (head*128 + col)*128 + page
    tl.store(PART+dst, tl.sum(x,1))
    tl.store(PART+65536+dst, tl.max(tl.abs(x),1))


@triton.jit
def _affine(PART, META, PEAK: tl.constexpr):
    ch = tl.program_id(0)
    page = tl.arange(0,128)
    x = tl.load(PART+ch*128+page, page < 124, 0.)
    peak = tl.load(PART+65536+ch*128+page, page < 124, 0.)
    tl.store(META+ch, tl.sum(x,0) * (1./7936.))
    tl.store(META+512+ch, tl.maximum(tl.max(peak,0),1.e-5) * (1./PEAK))


@triton.jit
def _prepare(K, V, KS, VS, TABLE, KL, VL, HALF, KSL, META,
             CTX: tl.constexpr, KSTR: tl.constexpr, VSTR: tl.constexpr,
             KSSTR: tl.constexpr, VSSTR: tl.constexpr,
             LOG2_SCALE: tl.constexpr, E4: tl.constexpr, PREFIX: tl.constexpr,
             SUFFIX: tl.constexpr, BLOCK: tl.constexpr, COLS: tl.constexpr,
             MAJOR: tl.constexpr, EPI: tl.constexpr):
    group = tl.program_id(0)
    chunk = group // 4
    head = group % 4
    tid = chunk*BLOCK + tl.arange(0, BLOCK)
    col = tl.program_id(1) * COLS + tl.arange(0,COLS)
    p = chunk // (64 // BLOCK)
    page = tl.load(TABLE+p)
    row = tid % 64
    dim = row*4 + head
    key = tl.load(K + page*KSTR + head*8192 + row[:,None]*128 + col[None,:])
    code = tl.load(V + page*VSTR + head*8192 + col[None,:]*64 + row[:,None])
    vscale = tl.load(VS + page*VSSTR + dim)
    kscale = tl.load(KS + page*KSSTR + dim)
    value = code.to(tl.float32)*vscale[:,None]
    offset = (tid*4+head)[:,None]*128 + col[None,:]
    kdest = (p*4 + head)*8192 + row[:,None]*128 + col[None,:] if MAJOR else offset
    tl.store(KL + kdest, key)
    if tl.program_id(1)==0:
        tl.store(KSL + (p*4+head)*64 + row, kscale * LOG2_SCALE)
    bias = tl.load(META+head*128+col)
    step = tl.load(META+512+head*128+col)
    vr = (value-bias[None,:]) / step[None,:]
    if (p < PREFIX) | (p >= CTX//64 - 128 - SUFFIX):
        protected = vr if EPI else value
        tl.store(HALF + offset, protected.to(tl.float16))
    if (p >= PREFIX) & (p < CTX//64 - SUFFIX):
        if E4:
            codes = tl.minimum(448., tl.maximum(-448.,vr)).to(tl.float8e4nv).to(tl.int8, bitcast=True)
        else:
            clipped = tl.minimum(127., tl.maximum(-127.,vr))
            codes = ((clipped+12582912.).to(tl.int32, bitcast=True)-1262485504).to(tl.int8)
        tl.store(VL + kdest, codes)


@cache
def entries(history, tail):
    libs, elems = frozen._history_entries(False, True, True, True, history)
    t = ctypes.CDLL(tail)
    assert t.flagos_prefill_state_group_elements()==elems
    fn = t.flagos_paged_w8a8_part
    fn.argtypes = libs[1][1].argtypes
    fn.restype = ctypes.c_int
    return (libs[0], (t, fn)), elems


class Workspace:
    def __init__(self, tensors, history, tail, recipe, block=16, cols=128):
        self.q, self.k, self.v, self.table, self.seq, offsets, ctx, self.scale = tensors
        self.context = ctx
        assert ctx in (16384,24576,32768) and ctx%64==0
        assert self.q.codes.shape==(8192,32,128) and self.q.bits==self.k.bits==self.v.bits==8
        assert self.k.codes.stride()[1:]==(128,8192,1) and self.v.codes.stride()[1:]==(1,8192,64)
        assert self.table.is_contiguous() and self.table.size(1)>=ctx//64
        assert self.seq.numel()==1 and offsets.numel()==2
        self.recipe = recipe
        self.block, self.cols = block, cols
        self.parts, count = entries(str(history), str(tail))
        flags = self.recipe.split("-")
        self.e4 = flags[0]=="e4"
        assert self.e4 or flags[0]=="u8"
        guard, = [f for f in flags if f.startswith("g") and "x" in f]
        self.prefix, self.suffix = map(int,guard[1:].split("x"))
        assert self.prefix+self.suffix < 128
        self.epi = "epi" in flags
        self.major = "hm" in flags
        self.pages = n = ctx//64
        def buf(shape,dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device=self.q.codes.device)
        self.hist = buf((n,64,4,128),torch.int8)
        self.key = torch.empty_like(self.hist)
        self.value = torch.empty_like(self.hist,dtype=torch.float16)
        self.scales = buf(n*256+1024)
        self.meta = self.scales[n*256:]
        self.linear = torch.arange(n, dtype=torch.int32, device=self.q.codes.device)
        self.state = buf((32,256,count))
        self.lse = buf((32,8192))

    def calibrate(self):
        self.scratch = torch.empty((2,512,128),device=self.q.codes.device,dtype=torch.float32)
        v = self.v
        _page_stats[(4*124,4)](v.codes,v.scales,self.table,self.scratch,
                               v.codes.stride(0),v.scales.stride(0),32,num_warps=4)
        _affine[(512,)](self.scratch,self.meta,254. if self.e4 else 127.,num_warps=1)

    def stage(self):
        k,v = self.k,self.v
        _prepare[(self.context*4//self.block,128//self.cols)](
            k.codes,v.codes,k.scales,v.scales,self.table,self.key,self.hist,self.value,self.scales,self.meta,
            self.context,k.codes.stride(0),v.codes.stride(0),k.scales.stride(0),v.scales.stride(0),
            self.scale*math.log2(math.e),self.e4,self.prefix,self.suffix,self.block,self.cols,self.major,self.epi,
            num_warps=4)

    def launch(self, part, out):
        v = self.hist if part==0 else self.value
        args = (self.q.codes,self.key,v,self.q.scales,self.scales,self.linear,self.seq,out,self.lse,self.state)
        status = self.parts[part][1](*[a.data_ptr() for a in args],
                                    8192,self.context,self.pages,self.pages,32768,256,32768,self.scale,torch.musa.current_stream().musa_stream)
        if status:
            raise RuntimeError(f"part {part} returned status {status}")

    def run(self,out, previous=None):
        if previous is None:
            self.calibrate()
        else:
            self.meta.copy_(previous)
        self.stage()
        self.launch(0,out)
        self.launch(1,out)
        return out
