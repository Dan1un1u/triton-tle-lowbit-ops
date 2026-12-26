"""Optional row compaction for guarded long-chunk repairs only."""
import torch
import triton
import triton.language as tl
from pv_reduction import scatter
from triton.experimental import tle
import pv_sparse_raw as raw


@triton.jit
def gather_native(Q,QS,Pos,AQ,Steps,HS:tl.constexpr,TS:tl.constexpr):
    tle.raw.call(raw.pv_fetch_rows,(Q,QS,Pos,AQ,Steps,tl.full((),HS,tl.int32),
                                  tl.full((),TS,tl.int32),tl.program_id(0)))


@triton.jit
def write_native(Scratch,Pos,Counts,Out):
    tle.raw.call(raw.pv_store_rows,(Scratch,Pos,Counts,Out,tl.program_id(0)))


@triton.jit
def make_mask(Loc,Masks):
    tle.raw.call(raw.pv_build_mask,(Loc,Masks,tl.program_id(0)))


@triton.jit
def recompute(Q,K,V,QS,KS,Heads,Masks,Num,Peak,Mass,
              NK:tl.constexpr, SPLITS:tl.constexpr, BQ:tl.constexpr, BK:tl.constexpr):
    lane=tl.program_id(1)
    seg=tl.program_id(2)
    h=tl.load(Heads+lane).to(tl.int32)
    r=tl.arange(0,BQ)
    t=tl.arange(0,BK)
    d=tl.arange(0,128)
    base=(lane*SPLITS+seg)*BQ
    first=seg*BK
    a=tl.load(tl.make_block_ptr(Q+lane*BQ*128,(BQ,128),(128,1),(0,0),(BQ,128),(1,0)))
    x=tl.load(tl.make_block_ptr(K+h*NK*128,(NK,128),(128,1),(first,0),(BK,128),(1,0)))
    qs=tl.load(QS+lane*BQ+r)
    ks=tl.load(KS+h*NK+first+t)
    raw=tl.dot(x,tl.trans(a),out_dtype=tl.int32)
    scaled=(raw.to(tl.float32)*qs[None,:])*ks[:,None]
    m=tl.where(seg<SPLITS-32,0,lane*32+seg-SPLITS+33)
    live=tl.load(tl.make_block_ptr(Masks+m*BK*BQ,(BK,BQ),(BQ,1),(0,0),(BK,BQ),(1,0)))
    score=scaled+(live-1.)*10000.
    peak=tl.max(score,axis=0)
    p=tl.exp(score-peak[None,:])*live
    tl.store(Peak+base+r,peak)
    tl.store(Mass+base+r,tl.sum(p,axis=0))
    v=tl.load(tl.make_block_ptr(V+h*NK*128,(NK,128),(128,1),(first,0),(BK,128),(1,0)))
    mat=tl.dot(tl.trans(p.to(tl.bfloat16)),v,out_dtype=tl.float32)
    tl.store(tl.make_block_ptr(Num+base*128,(BQ,128),(128,1),(0,0),(BQ,128),(1,0)),mat)


def lane_launch(kernel,unit,lanes,*args,bind=False,**opts):
    """One program geometry per 128-row group, dynamic count at dispatch.

    Restricted to the five XPU3 launches tested by grid_variants.py. These
    compute indices via program_id and neither specialize on num_programs
    nor use an interleaved single-wave grid. Keep type, pointer-alignment,
    stride, context and every other constexpr in Triton's own cache key.
    """
    assert 1<=lanes<=32
    if len(unit)==3:
        assert unit[:2]==(1,1) and unit[2] in (96,128)
        grid=(1,lanes,unit[2])
    else:
        assert unit in ((4,),(128,))
        grid=(unit[0]*lanes,)
    if not bind:
        return kernel[grid](*args,**opts)
    # Always use the public compiled launcher with the current device stream.
    # Warmup compiles the template, it does not execute a dummy workload.
    compiled=kernel.run(*args,grid=unit,warmup=True,**opts)
    if hasattr(compiled,"result"):
        compiled=compiled.result()
    compiled[grid+(1,)*(3-len(grid))](*args)
    return compiled


def build(q,k,v,qs,ks,meta,out,*,bind=False):
    heads,loc,valid=(m.cuda() for m in meta)
    lanes=heads.numel()
    assert 0<lanes<=32 and out.is_contiguous()
    nk=k.shape[1]
    assert nk in (24576,32768) and k.is_contiguous() and v.is_contiguous()
    masks=torch.empty((1+lanes*32,256,128),device=q.device,dtype=torch.float32)
    masks[0].fill_(1.)
    split=nk//256
    staging=torch.empty_like(out)
    aq=torch.empty((lanes,128,128),device=q.device,dtype=torch.int8)
    steps=torch.empty((lanes,128),device=q.device,dtype=torch.float32)
    nums=torch.empty((lanes,split,128,128),device=q.device,dtype=torch.float32)
    peaks=torch.empty((lanes,split,128),device=q.device,dtype=torch.float32)
    masses=torch.empty_like(peaks)
    temp_heads=torch.arange(lanes,device=q.device,dtype=torch.int32)
    temp_tiles=torch.zeros_like(heads)
    opts=dict(enable_fp_fusion=False,num_stages=1)
    counts=[0]
    def submit(kernel,unit,*args,**kw):
        lane_launch(kernel,unit,lanes,*args,bind=bind,**kw)
        if bind:
            counts[0]+=1
    def prepare():
        submit(gather_native,(4,),q,qs,loc,aq,steps,*q.stride()[:2],**opts)
        submit(make_mask,(128,),loc,masks,**opts)
    def compute():
        submit(recompute,(1,1,split),aq,k,v,steps,ks,heads,masks,nums,peaks,masses,nk,split,128,256,
                                   exp_range="-72:48",isCloseMemoryAsync=True,**opts)
    def combine():
        scatter(lanes,temp_heads,temp_tiles,nums,peaks,masses,staging,128,False,3,submit=submit if bind else None)
    def restore():
        submit(write_native,(4,),staging,loc,valid,out,**opts)
    def run():
        counts[0]=0
        prepare()
        compute()
        combine()
        restore()
    run.bound_calls=counts
    run.stages=(prepare,compute,combine,restore)
    return run

@triton.jit
def risk(Mass,Peak,Inverse,Packed,LOW:tl.constexpr):
    tle.raw.call(raw.pv_risk_bits,(Mass,Peak,Inverse,Packed,tl.full((),LOW,tl.float32),tl.program_id(0)))


def choose(job,q,k,v,qs,ks,plan,out,*,inverse=None):
    from pv_features import TARGETED, MERGE, POLICY, BIND_ROWS, TARGET_POLICIES
    from pv_row_plan import make_plan
    job.target_rows=None
    windows=sum(len(tiles) for _,tiles in plan)
    if not TARGETED or k.size(1) not in (24576,32768) or windows<TARGETED:
        return None
    if not (MERGE and POLICY in TARGET_POLICIES):
        raise ValueError("Selective repair requires regular order with grouped recovery")
    if inverse is None:
        inverse=job.shift_reference[1]
    packed=torch.empty((512,16),dtype=torch.int32,device=q.device)
    low=.05*2**(-job.p_shift)
    risk[(64,)](job.mass_buffer,job.upper,inverse.to(torch.int32).contiguous(),packed,low,
                 enable_fp_fusion=False,num_stages=1)
    pieces,rows=make_plan(packed.cpu().numpy(),plan)
    if len(pieces[0])>min(32,windows//2):
        return None
    meta=tuple(torch.from_numpy(part) for part in pieces)
    job.target_rows=torch.from_numpy(rows)
    return build(q,k,v,qs,ks,meta,out,bind=bool(BIND_ROWS))
