"""D298. One wave owns a head stripe, including peak and denominator.

Keep all 257 partial rows, masks, scale precision and the producer unchanged.
Measure how many BF16 elements change when moving a reduction to a wave.
"""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl

from page_device import storage, issue, merge
from bench_five import paired
from moe_next import binary_id
from moe_replay import compiled_instructions
from page_traffic import place


@triton.jit
def _stripe(Partial, Maximum, Mass, Out, HEADS:tl.constexpr, PERM:tl.constexpr, COARSE:tl.constexpr):
    # One 16B segment per head in each split, striped over four to eight heads.
    g=tl.program_id(0)
    kv=g//(256//HEADS)
    start=kv*257
    split=tl.arange(0,256)
    if PERM==1:
        split=(split&3)*64+(split//4)
    elif PERM==2:
        split=(split&15)*16+(split//16)
    index=start+split
    lane=tl.arange(0,HEADS*4)
    offset=(g*HEADS*4)%1024
    if COARSE>=2:
        # D300. At CTA g the packet starts on a multiple of HEADS*4
        # floats. The compiler may lose this fact through the modulo.
        offset=tl.multiple_of(offset,HEADS*4)
    part=offset+lane
    if COARSE>=2:
        part=tl.max_contiguous(tl.multiple_of(part,HEADS*4),HEADS*4)
    raw=tl.load(Partial+index[:,None]*1024+part[None,:])
    finish=tl.load(Partial+(start+256)*1024+part)
    head=(offset//4)%8+tl.arange(0,HEADS)
    if COARSE>=2:
        head=tl.max_contiguous(tl.multiple_of(head,HEADS),HEADS)
    if COARSE==1 or COARSE==3:
        head=tl.inline_asm_elementwise("v_mov_b32 $0, $1",constraints="=v,v",
             args=[head],dtype=tl.int32,is_pure=True,pack=1)
    meta=index[:,None]*8+head[None,:]
    last=(start+256)*8+head
    x=tl.load(Maximum+meta)
    t=tl.load(Maximum+last)
    mx=tl.maximum(tl.max(x,0),t)
    peak=tl.where(mx==-float("inf"),0.,mx)
    a=tl.exp2(x-peak[None,:])
    b=tl.exp2(t-peak)
    den=tl.sum(a*tl.load(Mass+meta),0)+b*tl.load(Mass+last)
    y=tl.sum(tl.reshape(raw,(256,HEADS,4))*a[:,:,None],0)+tl.reshape(finish,(HEADS,4))*b[:,None]
    dst=(kv*8+part//4%8)*128+(part//128)*16+((part//32)%4)+(part%4)*4
    tl.store(Out+dst,tl.reshape(y/tl.maximum(den,1.)[:,None],(HEADS*4,)))


def launch(mode,buf,y):
    if mode is None:
        return merge(12,buf,y)
    heads,perm,coarse,*waves=mode
    assert heads in (1,2,4,8)
    return _stripe[(1024//heads,)](*buf,y,heads,perm,coarse,num_warps=waves[0] if waves else 1)


def run(cases,lib,report,opts):
    from page_replay import delta
    plans={"stock":None,"four":(4,0,0),"two":(2,0,0),"eight":(8,0,0),
           "vec4":(4,0,2),"vec4_lane":(4,0,3),"vec2":(2,0,2),"vec4_2w":(4,0,2,2),
           "vec8":(8,0,2),"vec8_2w":(8,0,2,2),"vec8_4w":(8,0,2,4)}
    count=len(cases)
    buffers=[storage(32896,"cuda") for _ in cases]
    out={k:[torch.empty_like(ref[0]) for _,ref in cases] for k in plans}
    inputs=[data for data,_ in cases]

    def perform(tag,full,inspect=False):
        for data,t,y in zip(inputs,buffers,out[tag],strict=True):
            if full:
                issue(lib,43,*data,t)
            h=launch(plans[tag],t,y)
        if inspect:
            return {**binary_id(h),**compiled_instructions(h)}
        return tuple(out[tag])

    def check(key):
        checks={}
        for tag in plans:
            binary=perform(tag,True,True)
            diffs=[int(torch.count_nonzero(a!=b)) for a,b in zip(out[tag],out["stock"],strict=True)]
            ref=[delta(a,r[0]) for a,(_,r) in zip(out[tag],cases,strict=True)]
            dev=[delta(a,b) for a,b in zip(out[tag],out["stock"],strict=True)]
            assert max(ref+dev)<.01,(tag,ref,dev)
            checks[tag]=dict(different=diffs,reference=ref,delta=dev,binary=binary)
            print(key,tag,diffs,binary["vgprs"],binary["spills"],binary["static"].get("s_barrier",0),flush=True)
        report[key]=checks

    def time(key,full):
        times,_=paired({k:(lambda k=k:perform(k,full)) for k in plans},
                       rounds=opts.rounds,burst=opts.burst)
        print(key,{k:round(v/count,3) for k,v in times["median_us"].items()},flush=True)
        report[key]=times
    report.update(plans=plans,mode=43,diagnostic=True)
    check("random")
    time("merge",False)
    time("random_full",True)
    inputs=[place(data,65536,rotate=True) for data,_ in cases]
    check("logical")
    time("logical_full",True)
    report["complete"]=True
    Path("stripe.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
