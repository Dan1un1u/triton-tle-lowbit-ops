"""D281. Match page statistics to the lane that consumes its float4 packet.

Only the final reduction changes. The 257 sets of maxima, masses, and 1024
numerators are written by exactly the same pair kernel in every comparison.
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
def _aligned_merge(Partial, Maximum, Mass, Out, PACKETS:tl.constexpr, FORM:tl.constexpr):
    kv = tl.program_id(0)
    group = tl.program_id(1)
    lane = tl.arange(0, PACKETS*8)
    head = lane % 8
    if FORM == 1:
        # The ordinary contiguous metadata load owns four heads/lane;
        # the vector numerator load owns four channels of *one* head.
        # One opaque lane identity asks for scalar metadata transactions.
        head = tl.inline_asm_elementwise("v_mov_b32 $0, $1", constraints="=v,v",
                                         args=[head], dtype=tl.int32, is_pure=True, pack=1)
    start = kv * 257
    base = start + tl.arange(0,256)
    width:tl.constexpr = PACKETS*32
    part = group*width + tl.arange(0,width)
    raw = tl.load(Partial+base[:,None]*1024+part[None,:])
    end = tl.load(Partial+(start+256)*1024+part)
    index = base[:,None]*8+head[None,:]
    last = (start+256)*8+head
    x = tl.load(Maximum+index)
    tail = tl.load(Maximum+last)
    peak = tl.maximum(tl.max(x,0),tail)
    safe = tl.where(peak==-float("inf"),0.,peak)
    a = tl.exp2(x-safe[None,:])
    b = tl.exp2(tail-safe)
    den = tl.sum(a*tl.load(Mass+index),0) + b*tl.load(Mass+last)
    values = tl.reshape(raw, (256,PACKETS*8,4))
    y = tl.sum(values*a[:,:,None],0) + tl.reshape(end,(PACKETS*8,4))*b[:,None]
    out = y/tl.maximum(den,1.)[:,None]
    row = kv*8+(part//4)%8
    col = (part//128)*16+((part//32)%4)+(part%4)*4
    tl.store(Out+row*128+col,tl.reshape(out,(width,)))


def run(cases, lib, report, opts):
    from page_replay import delta
    plans = {"stock":None, "stock1":None, "flat":(2,4,0), "lane":(2,4,1),
             "flat1":(1,4,0), "lane1":(1,4,1), "lane2w":(1,2,1)}
    count=len(cases)
    buffers=[storage(32896,"cuda") for _ in cases]
    out={k:[torch.empty_like(ref[0]) for _,ref in cases] for k in plans}
    inputs=[data for data,_ in cases]
    def perform(tag,full,code=False):
        plan=plans[tag]
        for data, buf, y in zip(inputs,buffers,out[tag],strict=True):
            if full:
                issue(lib,43,*data,buf)
            if plan is None:
                h=merge(12 if tag=="stock" else 11,buf,y)
            else:
                width,waves,form=plan
                h=_aligned_merge[(4,32//width)](*buf, y, width, form,num_warps=waves)
        if code:
            return dict(**binary_id(h),**compiled_instructions(h))
        return tuple(out[tag])
    def check(key):
        checks={}
        for tag in plans:
            binary=perform(tag,True,True)
            diffs=[int(torch.count_nonzero(a!=b)) for a,b in zip(out[tag],out["stock"],strict=True)]
            ref=[delta(a,r[0]) for a,(_,r) in zip(out[tag],cases,strict=True)]
            dev=[delta(a,b) for a,b in zip(out[tag],out["stock"],strict=True)]
            assert max(ref+dev)<.01
            checks[tag]=dict(different=diffs,reference=ref,delta=dev,binary=binary)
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
    Path("reduction.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
