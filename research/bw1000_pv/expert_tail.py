"""D262. Consume 8 BF16 Gate/Up pairs, dynamic W8A8 Down and weighted sum.
Numbers from this diagnostic are for the entire expert tail. The exact gate
rows come from Decode. Unmodified layer weights come from the corresponding
Prefill capture. No logits, weights or individual activations are exported.
"""
import argparse
import json
import re
from pathlib import Path

import torch
import triton
import triton.language as tl

from backends.hygon_bw1000.decode_epilogue import down_and_combine
from portable.swiglu import swiglu_int8, _swiglu_codes
from bench_five import paired
from o_replay import fingerprint


@triton.jit
def _act(Gate, P):
    a=tl.load(Gate+P).to(tl.float32)
    b=tl.load(Gate+P+768).to(tl.float32)
    return (a*tl.sigmoid(a)*b).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pack4(x):
    a,b=tl.split(tl.reshape(x.to(tl.int32),(8,128,2)))
    words=(a&255)|((b&255)<<8)
    lo,hi=tl.split(tl.reshape(words,(8,64,2)))
    return lo|(hi<<16)


@triton.jit
def _dot(w,x,init):
    return tl.inline_asm_elementwise("v_dot4_i32_i8 $0, $1, $2, $3",
        constraints="=v,v,v,v",args=[w,x[:,None,:],init],
        dtype=tl.int32,is_pure=True,pack=1)


@triton.jit
def _decode_tail(Gate,C,Scale,W,WS,IDs,Prob,Y,
                 N:tl.constexpr,Early:tl.constexpr,Fused:tl.constexpr,Factor:tl.constexpr):
    pid=tl.program_id(0)
    col=pid*N+tl.arange(0,N)
    expert=tl.arange(0,8)
    k=tl.arange(0,64)
    ids=tl.load(IDs+expert).to(tl.int32)
    wp=W.to(tl.pointer_type(tl.int32))+(ids[:,None,None]*2048+col[None,:,None])*192+k[None,None,:]
    if Early:
        w0=tl.load(wp)
        w1=tl.load(wp+64)
        w2=tl.load(wp+128)
    if Fused:
        loc=tl.arange(0,256)
        idx=expert[:,None]*1536+loc[None,:]
        t0=_act(Gate,idx)
        t1=_act(Gate,idx+256)
        t2=_act(Gate,idx+512)
        local=tl.maximum(tl.abs(t0),tl.maximum(tl.abs(t1),tl.abs(t2)))
        sx=tl.max(local,axis=1)*(1./127.)
        u0=_swiglu_codes(t0,sx[:,None])
        u1=_swiglu_codes(t1,sx[:,None])
        u2=_swiglu_codes(t2,sx[:,None])
        if C is not None:
            if pid==0:
                j=expert[:,None]*768+loc[None,:]
                tl.store(C+j,u0)
                tl.store(C+j+256,u1)
                tl.store(C+j+512,u2)
                tl.store(Scale+expert,sx)
        a0=_pack4(u0)
        a1=_pack4(u1)
        a2=_pack4(u2)
    else:
        addr=C.to(tl.pointer_type(tl.int32))+expert[:,None]*192+k[None,:]
        a0=tl.load(addr)
        a1=tl.load(addr+64)
        a2=tl.load(addr+128)
        sx=tl.load(Scale+expert)
    if not Early:
        w0=tl.load(wp)
        w1=tl.load(wp+64)
        w2=tl.load(wp+128)
    d0=_dot(w0,a0,tl.full((8,N,64),0,tl.int32))
    d1=_dot(w1,a1,d0)
    d2=_dot(w2,a2,d1)
    sw=tl.load(WS+ids[:,None]*2048+col[None,:]).to(tl.float32)
    y=(tl.sum(d2,2).to(tl.float32)*sx[:,None]*sw).to(tl.bfloat16).to(tl.float32)
    weight=tl.load(Prob+expert).to(tl.float32)
    tl.store(Y+col,tl.sum(y*weight[:,None],0)*Factor)


def run(case,mode,check=False,meta=None):
    x,w,ws,ids,weights,factor=case
    if mode is None:
        c,s=swiglu_int8(x)
        y=down_and_combine(c,w,s,ws,ids,weights,factor=factor,tile_n=4,tile_k=64,warps=4)
    else:
        n,early,fused,warps=mode
        if fused:
            c=torch.empty((8,768),device=x.device,dtype=torch.int8) if check else None
            s=torch.empty((8,),device=x.device,dtype=torch.float32) if check else None
        else:
            c,s=swiglu_int8(x)
        y=torch.empty((1,2048),device=x.device,dtype=torch.bfloat16)
        kernel=_decode_tail[(2048//n,)](x,c,s,w,ws,ids,weights,y,n,early,fused,factor,
                                        num_warps=warps,num_stages=1,enable_fp_fusion=False)
        if meta is not None:
            meta.update(fingerprint(kernel))
    return (y,c,s) if check else y


def cases_from_graph():
    root=Path("/cases")
    records=json.loads((root/"inputs.json").read_bytes())
    assert records["replays"]==127
    first=Path("/first")
    assert json.loads((first/"index.json").read_bytes())["graph_replays"]==127
    logits=torch.load(root/"selected-logits.pt",weights_only=True,map_location="cuda:0")
    assert logits.shape==(8,128) and torch.isfinite(logits).all()
    result=[]
    subset=[]
    for file in sorted(first.glob("block*-layer*.pt")):
        layer=int(re.search(r"layer(\d+)",file.stem)[1])
        j=records["layers"].index(layer)
        item,=[t for t in records["items"] if t["tag"]=="gate" and t["layer"]==layer]
        ref=torch.load(root/item["name"],weights_only=True,map_location="cuda:0")
        x,ids=ref["y"],ref["ids"].int()
        prob=logits[j].float().index_select(0,ids).softmax(0)
        assert torch.equal(logits[j].index_select(0,ids).sort().values,logits[j].topk(8).values.sort().values)
        source=torch.load(file,weights_only=True,map_location="cpu")
        w,ws=source["dw"].cuda(),source["dws"].cuda()
        assert w.shape==(128,2048,768) and w.dtype==torch.int8 and ws.numel()==128*2048
        assert x.shape==(8,1536) and x.dtype==torch.bfloat16
        result.append((x,w,ws,ids,prob,float(source["factor"])))
        subset.append(layer)
        del source
    assert subset==[0,12,24,47]
    return result,subset


def reference(data):
    x,w,s,ids,p,f=data
    g,h=x.float().chunk(2,-1)
    mid=(g*g.sigmoid()*h).bfloat16().float()
    scale=mid.abs().amax(1)*(1./127.)
    code=(mid/torch.where(scale[:,None]>0.,scale[:,None],1.)).round().clamp(-127.,127.).to(torch.int8)
    dot=(w.index_select(0,ids).int()*code[:,None,:].int()).sum(-1,dtype=torch.int32)
    down=(dot.float()*scale[:,None]*s.view(-1,2048).index_select(0,ids).float()).bfloat16()
    out=((down.float()*p[:,None]).sum(0)*f).bfloat16().view(1,2048)
    return out,code,scale


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--rounds",type=int,default=51)
    args=parser.parse_args()
    torch.set_num_threads(4)
    cases,layers=cases_from_graph()
    refs=[reference(d) for d in cases]
    base=[run(d,None,True) for d in cases]
    methods={"base":None, "split":(4,True,False,4),"late":(4,False,True,4),
             "early":(4,True,True,4),"wave":(4,True,True,8),
             "wide":(8,True,True,8),"share":(8,True,False,8)}
    info={}
    def block(k):
        return tuple(run(c,methods[k]) for c in cases)
    def error(a,b):
        return float((a.float()-b.float()).norm()/b.float().norm().clamp_min(1.e-20))
    checks={}
    for k,mode in methods.items():
        info[k]={}
        run(cases[0],mode,meta=info[k])
        checks[k]=[]
        for data,target,original in zip(cases,refs,base,strict=True):
            y=run(data,mode,True)
            checks[k].append(dict(changed=[int((a!=b).sum()) for a,b in zip(y,original,strict=True)],
                                  l2=[error(a,b) for a,b in zip(y,target,strict=True)]))
        print(k,checks[k][0],flush=True)
    timing,outputs=paired({k:lambda k=k:block(k) for k in methods},rounds=args.rounds,burst=10)
    for k,row in outputs.items():
        for y,known,test,ref in zip(row,outputs["base"],checks[k],refs,strict=True):
            test.update(timed=int((y!=known).sum()),timed_l2=error(y,ref[0]))
        print(k,timing["median_us"][k]/4,max(r["timed"] for r in checks[k]),flush=True)
    report=dict(complete=True,source="gate and logits from decode with same-layer prefill weights",
                layers=layers,methods=methods,isa=info,timing=timing,tests=checks)
    Path("expert-tail.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    with torch.no_grad():
        main()
