"""M126. Do compact column bands help the packed Down writer *and* its reader?

Keep the consumer's reduction order and the 256 MiB address range. One CTA
produces 256 BF16 columns and four consecutive stripes. The mapping is local
and bijective, so neither extra storage nor a separate transpose is needed.
"""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from bench_five import paired
from ffn_isa import inspect
from ffn_round import _bf
from ffn_dw_live import pack_checked
from ffn_place import _address, _order_read, finish
from ffn_candidate import mapped
from ffn_quarter_dw import _multiply, _store4
from moe_next import binary_id
import ffn_ops as ops

CASES={"pd16":0,"mirror":2048,"xor_column":-1,"xor_slow":-2,"xor_row":-3,
       "swap":-4,"raw_xor":-5}


@triton.jit
def _publish(Y,A,S,U,row,first,valid,M:tl.constexpr,N:tl.constexpr,B:tl.constexpr):
    if N==64:
        c=first+tl.arange(0,64)
        v=_bf(A.to(tl.float32)*S[:,None]*tl.load(U+c)[None,:],True)
        tl.store(Y+_address(row,c,B,2048),v,valid[:,None])
    else:
        x,y=tl.split(tl.trans(tl.reshape(A,(M,2,N//2)),(0,2,1)))
        _publish(Y,x,S,U,row,first,valid,M,N//2,B)
        _publish(Y,y,S,U,row,first+N//2,valid,M,N//2,B)


@triton.jit
def _stripe(X,W,S,U,Y,t,j,M:tl.constexpr,B:tl.constexpr):
    a,s,row,e,valid=_multiply(X,W,S,t,j,M,16,64)
    _publish(Y,a,s,U+e*2048,row,j*256,valid,M,256,B)


@triton.jit
def _run(X,W,S,U,Packet,Y,B:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//8)
    j=pid%8
    if (t>>23)>64:
        _stripe(X,W,S,U,Y,t,j,128,B)
    elif (t>>23)>32:
        _stripe(X,W,S,U,Y,t,j,64,B)
    elif t>0:
        _stripe(X,W,S,U,Y,t,j,32,B)


def logical(y,n):
    if n>=0: return y
    row=torch.arange(65536,device=y.device)[:,None]
    col=torch.arange(8,device=y.device)[None,:]
    if n in (-1,-5): src=row*8+(col^(row%8))
    elif n==-2: src=row*8+(col^((row//8)%8))
    elif n==-3: src=(row^col)*8+col
    elif n==-4: src=(row//8*8+col)*8+row%8
    else: raise ValueError(n)
    return y.view(-1,256)[src].view_as(y)


def study(paths,r,args,load):
    from ffn_bits import reference
    from ffn_prefill_router import mismatch
    r.update(control="pd16",diagnostic=True,layout=60,bands=CASES,output_bytes=256*1024**2)
    def write(): Path("ffn-stripe-out.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    def note(name,h):
        ident=binary_id(h)
        assert r["binaries"].setdefault(name,ident)==ident
        if ident["sha256"] not in r["isa"]: r["isa"][ident["sha256"]]=inspect(h)
    for path in paths:
        d=load(path)
        reference(d)
        norm="next_gamma" in d
        assert norm==(d["call"]!=191)
        w=pack_checked(d["dw"],60)
        pkt=mapped(ops.maps(d["counts"]),"pd16")[2]
        base=finish(d["down"],"tier61",d,norm)
        def produce(name,verify=False):
            y=torch.empty_like(d["down"])
            if verify: y.fill_(float("nan"))
            cfg=dict(num_warps=8,num_stages=2,sched_latency="mmac5-ds10",enable_fp_fusion=False)
            bind=(d["mid"],w,d["scale"],d["dws"],pkt,y)
            if name=="pd16": k=_store4[(639*8,)](*bind,16,64,**cfg)
            else: k=_run[(639*8,)](*bind,CASES[name],**cfg)
            if verify: note(name+"_out",k)
            return y
        def consume(y,name,verify=False):
            if name=="pd16":
                ptr={}
                q=finish(y,"tier61",d,norm,ptr if verify else None)
                if verify:
                    for key,k in ptr.items(): note("pd16_"+key,k)
                return q
            skip=torch.empty_like(d["out"])
            codes=torch.empty_like(skip,dtype=torch.int8) if norm else None
            scales=y.new_empty((8192,),dtype=torch.float32) if norm else None
            h=_order_read[(8192 if norm else 65536,)](y,d["weights"],d["inverse"],
                 d.get("skip") if norm else None,d.get("next_gamma"),skip,codes,scales,
                 d["factor"],CASES[name],2048,0,norm,num_warps=4 if norm else 1,
                 num_stages=1,enable_fp_fusion=False)
            if verify: note(name+("_next" if norm else "_mix"),h)
            return (skip,codes,scales) if norm else (skip,)
        def diff(ys):
            return [int(mismatch(x,z)) for x,z in zip(ys,base,strict=True)]
        buf={}
        item=dict(site=d["call"],checks={})
        for key,n in CASES.items():
            v=produce(key,True)
            assert not mismatch(logical(v,n),d["down"])
            fail=diff(consume(v,key,True))
            item["checks"][key]=fail
            if not any(fail): buf[key]=v
        assert {"pd16","mirror"}<=set(buf)
        if "raw_xor" in buf and "xor_column" in buf:
            assert not mismatch(buf["xor_column"],buf["raw_xor"])
        for meter,call in (("write",produce),("read",lambda k:consume(buf[k],k)),
                           ("chain",lambda k:consume(produce(k),k))):
            trial,obs=paired({k:lambda name=k:call(name) for k in buf},rounds=r["rounds"],burst=args.burst)
            for k,v in obs.items():
                if meter=="write": assert not mismatch(logical(v,CASES[k]),d["down"])
                else: assert not any(diff(v))
            del obs,v
            item[meter]=trial
            print(d["call"],meter,trial["median_us"],flush=True)
        r["tests"].append(item)
        write()
    assert len(r["tests"])==4
    r["verified"]=True
    write()
