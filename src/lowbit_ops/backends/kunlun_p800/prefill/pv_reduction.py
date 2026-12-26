"""Combine guarded FP32 partial rows and scatter once into token-major BF16."""
import triton
import triton.language as tl
from triton.experimental import tle
import pv_merge_payload as raw


@triton.jit
def merge_weighted(Num, Weights, Heads, Tiles, Out, GROUP:tl.constexpr,
                   SPLITS:tl.constexpr, ROWS:tl.constexpr):
    pid=tl.program_id(0)
    lane=pid//(128//GROUP)
    tile=tl.load(Tiles+lane)
    head=tl.load(Heads+lane)
    tle.raw.call(raw.pv_merge_partial,(
        Num, Weights, Out, lane, tile, head, pid%(128//GROUP),
        tl.full((),GROUP,tl.int32),tl.full((),SPLITS,tl.int32),tl.full((),ROWS,tl.int32),
    ))


@triton.jit
def local_weights(Peak, Mass, Beta, SPLITS:tl.constexpr, PAD:tl.constexpr, ROWS:tl.constexpr):
    pid=tl.program_id(0)
    lane=pid//(128//ROWS)
    row=(pid%(128//ROWS))*ROWS
    seg=tl.arange(0,PAD)
    q=tl.arange(0,ROWS)
    addr=lane*SPLITS*128 + seg[:,None]*128 + (row+q[None,:])
    if SPLITS==PAD:
        peak=tl.load(Peak+addr)
        mass=tl.load(Mass+addr)
    else:
        peak=tl.load(Peak+addr,seg[:,None]<SPLITS,-1.e30)
        mass=tl.load(Mass+addr,seg[:,None]<SPLITS,0.)
    p=tl.exp(peak-tl.max(peak,axis=0)[None,:])
    w=p/tl.maximum(tl.sum(mass*p,axis=0),1.e-20)[None,:]
    if SPLITS==PAD:
        tl.store(Beta+addr,w)
    else:
        tl.store(Beta+addr,w,seg[:,None]<SPLITS)


@triton.jit
def merge_guarded(Num, Peak, Mass, Heads, Tiles, Out,
                  SPLITS:tl.constexpr, PAD:tl.constexpr, D:tl.constexpr, INLINE:tl.constexpr, PRE:tl.constexpr):
    r=tl.program_id(0)
    head=tl.load(Heads+r//128).to(tl.int32)
    block=tl.load(Tiles+r//128).to(tl.int32)
    row=r%128
    offset=(r//128)*(SPLITS*128)+row
    seg=tl.arange(0,PAD)
    j=tl.arange(0,D)
    col=tl.program_id(1)*D+j
    if PRE:
        if SPLITS==PAD:
            beta=tl.load(Peak+offset+seg*128)
        else:
            beta=tl.load(Peak+offset+seg*128,seg<SPLITS,0.)
    else:
        if SPLITS==PAD:
            peak=tl.load(Peak+offset+seg*128)
            mass=tl.load(Mass+offset+seg*128)
        else:
            peak=tl.load(Peak+offset+seg*128,seg<SPLITS,-1.e30)
            mass=tl.load(Mass+offset+seg*128,seg<SPLITS,0.)
        p=tl.exp(peak-tl.max(peak,axis=0))
        beta=p/tl.maximum(tl.sum(mass*p,axis=0),1.e-20)
    if INLINE:
        source=Num+offset*128+seg[:,None]*16384+col[None,:]
        if PAD==SPLITS:
            x=tl.load(source)
        else:
            x=tl.load(source,seg[:,None]<SPLITS,0.)
    else:
        ptr=tl.make_block_ptr(Num+offset*128,(SPLITS,128),(16384,1),
                              (0,tl.program_id(1)*D),(PAD,D),(1,0))
        if PAD==SPLITS:
            x=tl.load(ptr)
        else:
            x=tl.load(ptr,boundary_check=(0,),padding_option="zero")
    y=tl.sum(x*beta[:,None],axis=0)
    tl.store(Out+((block*128+row)*32+head)*128+col,y)


def scatter(rows,heads,tiles,nums,peaks,masses,out,cols,inline,pre=0,*,submit=None):
    split=nums.shape[1]
    assert rows<=nums.shape[0] and split in (32,64,96,128)
    assert nums.is_contiguous() and peaks.is_contiguous() and masses.is_contiguous()
    assert nums.shape[2:]==(128,128) and out.is_contiguous() and out.shape==(8192,32,128)
    assert cols in (32,64,128)
    if pre in (1,3):
        a=peaks[:rows]
        p=(a-a.amax(1,keepdim=True)).exp()
        peaks=p/(p*masses[:rows]).sum(1,keepdim=True).clamp_min(1.e-20)
    elif pre==2:
        import torch
        buf=torch.empty_like(peaks[:rows])
        local_weights[(rows*4,)](peaks,masses,buf,split,128 if split==96 else split,32,
                                  enable_fp_fusion=False,num_stages=1)
        peaks=buf
    if pre==3:
        per_core=1
        group=cols//4
        if submit is not None:
            # Only used by the contiguous, compacted row path.
            assert cols==128 and 1<=rows<=32 and split in (96,128)
            submit(merge_weighted,(4,),nums,peaks,heads,tiles,out,group,split,per_core,
                   enable_fp_fusion=False,num_stages=1)
        else:
            merge_weighted[(rows*(128//group),)](nums,peaks,heads,tiles,out,group,split,per_core,
                enable_fp_fusion=False,num_stages=1)
        return
    merge_guarded[(rows*128,128//cols)](nums,peaks,masses,heads,tiles,out,split,
        128 if split==96 else split,cols,inline,pre!=0,enable_fp_fusion=False,num_stages=1)
