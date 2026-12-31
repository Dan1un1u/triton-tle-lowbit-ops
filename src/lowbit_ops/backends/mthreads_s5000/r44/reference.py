"""Independent CPU reference from physical dynamic KV and Q, never kernel staging."""
import argparse
import json
import math
import hashlib
from pathlib import Path
import time

import torch


def spec(name):
    flags = name.split("-")
    if flags[0]=="fp":
        assert 'floatpv' in flags and 'wide' in flags
        return 0,0,0.,False
    guard, = [f for f in flags if f.startswith("g") and "x" in f]
    prefix, suffix = map(int,guard[1:].split("x"))
    assert flags[0] in ("u8","e4")
    margin = next((x for k,x in dict(m1=1.,margin=2.,m4=4.).items() if k in flags),0.)
    return prefix,suffix,margin,flags[0]=="e4"


def f8(x):
    return x.clamp(-448,448).to(torch.float8_e4m3fn).float()


def encode(v, e4, v_factor=1, zero_center=False, prefix_budget=False):
    fit = v[256:8192]
    center = torch.zeros_like(fit[0]) if zero_center else fit.mean(0)
    step = fit.abs().amax(0).clamp(min=1.e-5) * (1./(254 if e4 else 127))
    step=step*v_factor
    if prefix_budget:
        assert e4 and v_factor==1
        peak=v[64:8192].abs().amax(0)+center.abs()
        step=step*torch.exp2((peak/(224.*step)).clamp(min=1.).log2().ceil())
    x = (v-center)/step
    codes = f8(x) if e4 else x.round().clamp(-127,127)
    return center,step,codes


def reference(h, name, heads=32, v_factor=1, zero_center=False, prefix_budget=False):
    if __package__:
        from .pv_accuracy import policy
    else:
        from pv_accuracy import policy
    crest = policy(name) in ("crest", "crestfront")
    prefix,suffix,margin,e4 = spec(name)
    assert v_factor==1 or (e4 and "epi" in name.split("-") and v_factor in (2,4,8,16,32))
    ctx = h["context"]
    fp = name.startswith('fp-')
    assert ctx in (16384,24576,32768) or (fp and ctx==8192)
    assert torch.equal(h["table"][0,:ctx//64],h["page_ids"])
    q = h["q"][-8192:].float()
    qs = h["q_scale"][-8192:].float()
    assert torch.isfinite(qs).all() and qs.min()>0
    k = h["k"].float().reshape(ctx,4,128)
    ks = h["k_scale"].reshape(ctx,4)*(h["softmax_scale"]*math.log2(math.e))
    v = h["v"].float().reshape(ctx,4,128)*h["v_scale"].reshape(ctx,4,1)
    div = 256. if (e4 or fp) else 127.
    epi="epi" in name.split("-")
    per_page="page" in name.split("-")
    tight=bool({"tight","peak8"} & set(name.split("-")))
    narrow="narrow" in name.split("-") or tight
    guard_power = next((v for key,v in {"sum":6, "wide":5, "relaxed":4}.items() if key in name.split("-")),None)
    bidir=next((int(f[1:]) for f in name.split("-") if f in ("d0","d2","d3","d4","d5")),None)
    for head in range(heads):
        kv = head//8
        if head%8==0:
            if fp:
                c,d,vc=0.,1.,v[:,kv].half().float()
            else:
                c,d,vc=encode(v[:,kv],e4,v_factor,zero_center,prefix_budget)
            vhalf=(((v[:,kv]-c)/d) if epi else v[:,kv]).half().float()
            kt=k[:,kv].contiguous().T
        group = 160 if "h160" in name.split("-") else 320 if "h320" in name.split("-") else 480
        for base in range(0,8192,group):
            stop = min(base+group,8192)
            rows = slice(base,stop)
            last = ctx-8192+base
            h_end = last//64 - suffix
            active = (ctx-8192+stop+63)//64
            qstep = qs[rows,head,None]
            # For the 128-term QK and 64-term integer PV products every integer
            # partial sum fits exactly in FP32. Rebased cumulative PV uses INT32.
            scores=(q[rows,head] @ kt[:,:active*64])*ks[:active*64,kv]
            acc = torch.zeros((stop-base,128),dtype=torch.float32 if (e4 or per_page or fp) else torch.int32)
            den = torch.zeros_like(qstep)
            anchor = torch.full_like(den,-torch.inf)
            bound=torch.zeros_like(den)
            for page in range(prefix,h_end):
                sl=slice(64*page,64*page+64)
                s=scores[:,sl]
                if bidir is not None:
                    assert not e4 and not fp and not per_page
                    peak=s.amax(1,keepdim=True)*qstep
                    target=math.log2(126.)
                    if page==prefix:
                        anchor=peak-target
                        mul=torch.ones_like(den)
                    else:
                        delta=peak-anchor
                        floor=(torch.frexp(bound)[1]-1-15).clamp(max=0)
                        shift=torch.maximum((delta-target).ceil(),floor)
                        shift=torch.where((delta>target)|(delta<bidir),shift,0.)
                        mul=torch.exp2(-shift)
                        anchor=anchor+shift
                    bound=bound*mul+128.
                    p=torch.exp2(torch.addcmul(-anchor,s,qstep))
                    pc=p.round().clamp(0,127)
                    before=torch.where(mul==1.,acc,(acc.float()*mul).round().int())
                    acc=before+(pc@vc[sl]).int()
                    den=den*mul+p.sum(1,keepdim=True)
                    continue
                if guard_power is not None:
                    assert e4 or fp or narrow
                    if page==prefix:
                        anchor=torch.addcmul(torch.full_like(qstep,-6.9 if tight else -5.),s.amax(1,keepdim=True),qstep)
                    x=torch.exp2(torch.addcmul(-anchor,s,qstep))
                    parts=x.reshape(stop-base,8,8)
                    partial=parts[:,:,:4]+parts[:,:,4:]
                    partial=partial[:,:,:2]+partial[:,:,2:]
                    peak=(partial[:,:,0]+partial[:,:,1]).amax(1,keepdim=True)
                    if crest:
                        # Test the largest lane SUM, then target the largest
                        # single weight. Leave non-triggering rows unchanged.
                        pivot = torch.where(peak > 448, x.amax(1, keepdim=True), 32.)
                        mul = 32. / pivot
                        shift = pivot.log2() - 5.
                    elif tight:
                        if "peak8" in name.split("-"):
                            peak=x.amax(1,keepdim=True)
                        shift=torch.where(peak>127,((peak.view(torch.int32)+0x20000)>>23)-127-6,0)
                    else:
                        shift=torch.where(peak>(127 if narrow else 448),torch.frexp(peak)[1]-1-guard_power,0)
                    if not crest:
                        mul=torch.exp2(-shift.float())
                    p=x*mul
                    if narrow:
                        before=torch.where(mul==1.,acc,(acc.float()*mul).round().int())
                        acc=before+(p.round().clamp(0,127)@vc[sl]).int()
                    else:
                        acc=acc*mul+(p.half().float() if fp else f8(p))@vc[sl]
                    if {"diagren", "diagrenscalar"} & set(name.split("-")):
                        assert e4 and not fp
                        den=den*mul+f8(p).sum(1,keepdim=True)
                    elif "diagrenhalf" in name.split("-"):
                        # Only a throughput diagnostic. Its intermediate
                        # FP16 additions differ from both FP32 contracts.
                        raise ValueError("no reference for half-sum diagnostic")
                    else:
                        den=(den+x.sum(1,keepdim=True))*mul
                    anchor=anchor+shift
                    continue
                peak=s.amax(1,keepdim=True)
                high=torch.where(peak>anchor,peak+margin/qstep,anchor)
                mul=torch.exp2((anchor-high)*qstep)
                if per_page:
                    p=torch.exp2(torch.addcmul(math.log2(127.) - peak*qstep,s,qstep))
                    w=torch.exp2((peak-high)*qstep)
                    acc=acc*mul+(p.round().clamp(0,127)@vc[sl])*w
                    den=den*mul+w*p.sum(1,keepdim=True)
                    anchor=high
                    continue
                if e4:
                    p=torch.exp2(torch.addcmul(8. - high*qstep,s,qstep))
                    acc=acc*mul+f8(p)@vc[sl]
                else:
                    p=torch.exp2(torch.addcmul(math.log2(127.) - high*qstep,s,qstep))
                    pc=p.round().clamp(0,127)
                    accum=torch.where(mul==1.,acc,(acc.float()*mul).round().int())
                    acc=accum+(pc@vc[sl]).int()
                den=den*mul+p.sum(1,keepdim=True)
                anchor=high
            if bidir is not None or narrow:
                anchor=anchor+math.log2(127.)
            else:
                anchor=anchor+8 if guard_power is not None else anchor*qstep
            den=den/div
            num=acc.float()/div
            if not epi:
                num=num*d+den*c
            rowids=torch.arange(last,last+stop-base)[:,None]
            for page in list(range(prefix))+list(range(h_end,active)):
                sl=slice(64*page,64*page+64)
                s=scores[:,sl]*qstep
                s.masked_fill_(torch.arange(sl.start,sl.stop)[None,:]>rowids,-torch.inf)
                high=torch.maximum(anchor,s.amax(1,keepdim=True))
                mul=torch.exp2(anchor-high)
                p=torch.exp2(s-high)
                num=num*mul+p.half().float()@vhalf[sl]
                den=den*mul+p.sum(1,keepdim=True)
                anchor=high
            y=num/den
            if epi:
                y=y*d+c
            yield head,rows,y.bfloat16()


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("name")
    p.add_argument("--layer",type=int,default=47)
    p.add_argument("--context",type=int,default=32768)
    p.add_argument("--heads",type=int,default=32)
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--qkv",action="store_true",help="Re-encode the current BF16 block for the full boundary")
    p.add_argument("--projected",action="store_true",help="Load real common post-RoPE inputs from the replay")
    p.add_argument("--zero-center",action="store_true")
    p.add_argument("--prefix-budget",action="store_true",help="R51, one bit of causal headroom")
    p.add_argument("--v-factor",type=int,default=1,choices=(1,2,4,8,16,32))
    a=p.parse_args()
    assert not a.projected or a.qkv
    if a.prefix_budget:
        assert a.name.startswith("e4-") and a.v_factor==1 and (a.layer==0)==a.zero_center
    torch.set_num_threads(a.threads)
    t0=time.monotonic()
    actual=torch.load(a.directory/(a.name+".pt"),weights_only=True,map_location="cpu")
    f=Path(f"/fixtures/prefill-kv{a.context}-layer{a.layer}.pt")
    h=torch.load(f,weights_only=True,map_location="cpu")
    if a.qkv:
        post=torch.load(a.directory/"post.pt",weights_only=True,map_location="cpu") if a.projected else None
        for k in ("q","k","v"):
            s=k+"_scale"
            idx=slice(-8192,None) if k=="q" else slice(-128,None)
            bf=(h[k][idx].float()*h[s][idx][...,None]).bfloat16().float()
            if post is not None:
                bf=post[k].reshape(bf.shape).float()
            mx=bf.abs().amax(-1)
            h[s][idx]=torch.where(mx>0,mx*(1./127.),1.)
            h[k][idx]=(bf/h[s][idx][...,None]).round().clamp(-127,127).to(torch.int8)
    assert tuple(actual.shape)==(8192,32,128) and actual.dtype==torch.bfloat16
    e,n,count=0.,0.,0
    log=[]
    for head,rows,ref in reference(h,a.name,a.heads,a.v_factor,a.zero_center,a.prefix_budget):
        predicted=actual[rows,head].float()
        e+=float((predicted-ref.float()).square().double().sum())
        n+=float(ref.float().square().double().sum())
        count+=ref.numel()
        if rows.stop==8192:
            log.append(dict(head=head,err2=e,norm2=n))
            print(head,math.sqrt(e/n),round(time.monotonic()-t0,2),flush=True)
    result=dict(name=a.name,layer=a.layer,context=a.context,qkv_ready=a.qkv,projected=a.projected,pytorch_l2=math.sqrt(e/n),
                elements=count,by_head_cumulative=log,
                output_sha256=hashlib.sha256(actual.view(torch.uint8).numpy()).hexdigest())
    if a.prefix_budget:
        result["prefix_budget"]=True
    if a.zero_center:
        result["zero_center"]=True
    if a.v_factor!=1:
        result["v_factor"]=a.v_factor
    assert count==8192*128*a.heads
    fp=a.directory/(a.name+f".{a.heads}heads.json")
    fp.write_text(json.dumps(result,indent=2,allow_nan=False))
    assert result["pytorch_l2"]<.01


if __name__=="__main__":
    main()
