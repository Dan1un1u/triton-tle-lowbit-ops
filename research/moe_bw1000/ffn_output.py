"""M23. Projection epilogue and wave operand orientation, retaining every BF16 result."""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl
from ffn_round import _bf
import ffn_ops as ops
from moe_next import binary_id
from ffn_isa import inspect
from bench_five import paired


@triton.jit
def _output(X,W,SX,SW,Ends,TileEnds,Owner,Y,SWAP:tl.constexpr,FAST:tl.constexpr,
            PREDICATE:tl.constexpr,BK:tl.constexpr=128,TEST:tl.constexpr=0,
            PACKET:tl.constexpr=False):
    pos=tl.program_id(0)
    tile=pos//16
    j=pos%16
    word=tl.load(Owner+tile)
    if PACKET:
        e=tl.where(word>0,(word>>16)&127,128)
    else:
        e=word
    if e<128:
        if PACKET:
            first=word&65535
            stop=first+(word>>23)
            base=first
        else:
            base=tl.load(Ends+e-1,e>0,0)
            stop=tl.load(Ends+e)
            idx=tl.load(TileEnds+e-1,e>0,0)
            first=base+(tile-idx)*128
        row=first+tl.arange(0,128)
        col=j*128+tl.arange(0,128)
        if PREDICATE:
            src=row
        else:
            src=tl.where(row<stop,row,base)
        p=X+src[:,None]*768+tl.arange(0,BK)[None,:]
        q=W+e*2048*768+tl.arange(0,BK)[:,None]+col[None,:]*768
        acc=tl.zeros((128,128),dtype=tl.int32)
        for u in range(0,768,BK):
            if PREDICATE:
                a=tl.load(p+u,row[:,None]<stop,other=0)
            else:
                a=tl.load(p+u)
            b=tl.load(q+u)
            if SWAP:
                acc=tl.dot(tl.trans(b),tl.trans(a),acc,out_dtype=tl.int32)
            else:
                acc=tl.dot(a,b,acc,out_dtype=tl.int32)
        if PREDICATE:
            xs=tl.load(SX+src,row<stop,other=0.)
        else:
            xs=tl.load(SX+src)
        ws=tl.load(SW+e*2048+col)
        if TEST==1:
            # Diagnostic full-width sink. Do not pass to a consumer.
            y=acc.to(tl.uint16).to(tl.bfloat16,bitcast=True)
        elif TEST==2:
            y=acc.to(tl.int8)
        elif TEST==3:
            y=acc
        elif SWAP:
            y=tl.trans(_bf(acc.to(tl.float32)*xs[None,:]*ws[:,None],FAST))
        else:
            y=_bf(acc.to(tl.float32)*xs[:,None]*ws[None,:],FAST)
        tl.store(Y+row[:,None]*2048+col[None,:],y,row[:,None]<stop)


# force no change in K/N/block, FP accumulation order, post-quantization restoration.
OPTIONS={
    "s296":None,
    "cost":None,
    "clone":(False,False,True),
    "rne":(False,True,True),
    "stride":(False,False,False),
    "both":(False,True,False),
    "schedule":(False,True,False),
    "transpose":(True,True,False),
    "trans_cost":(True,True,False),
}


def down(c,s,w,ws,meta,key,handles=None,packet=False):
    opts=dict(sched_latency="mmac5-ds6") if key in ("cost","schedule","trans_cost") else {}
    flags=OPTIONS[key]
    if flags is None: return ops.down(c,s,w,ws,meta,handles,opts)
    y=torch.empty((65536,2048),device=c.device,dtype=torch.bfloat16)
    h=_output[(ops.TILES*16,)](c,w,s,ws,*meta,y,*flags,128,0,packet,num_warps=8,num_stages=2,
                              enable_fp_fusion=False,**opts)
    if handles is not None: handles["down"]=h
    return y


def trial(paths,r,args,load,oracle,check):
    r.update(diagnostic=True,meaning="S296 Down. No K or N, layout, output or scale change.")
    for path in paths:
        d=load(path)
        m=ops.maps(d["counts"])
        def single(key,h=None):
            return down(d["mid"],d["scale"],d["dw"],d["dws"],m,key,h)
        def full(key):
            inv=ops.invert(d["order"])
            c,s=ops.encode(ops.gate(d,ops.maps(d["counts"])))
            y=down(c,s,d["dw"],d["dws"],ops.maps(d["counts"]),key)
            return c,s,y,ops.merge(y,d["weights"],inv,d["factor"])
        rec=dict(site=d["call"],checks={})
        ref=oracle(d)
        used={}
        assert torch.isfinite(d["down"]).all()
        for key in OPTIONS:
            log={}
            got=single(key,log)
            assert torch.equal(got,d["down"]),key
            k=log["down"]
            code=binary_id(k)
            if key=="s296": assert code==r["reference"]["down"]
            assert r["binaries"].setdefault(key,code)==code
            dg=code["sha256"]
            if dg not in r["isa"]: r["isa"][dg]=inspect(k)
            if dg in used: continue
            used[dg]=key
            v=check(d,ref,full(key))
            assert v["ok"] and v["exact"],v
            rec["checks"][key]=v
            print("output",d["call"],key,dg[:12],code["vgprs"],flush=True)
        del ref,got
        for part in ("down","chain"):
            methods={k:lambda v=k:single(v) if part=="down" else full(v)[-1] for k in used.values()}
            t,vals=paired(methods,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(v,d["down" if part=="down" else "out"]) for v in vals.values())
            print("output",part,d["call"],t["median_us"],flush=True)
            rec[part]=t
            del vals
        r["tests"].append(rec)
        Path("ffn-output.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    r.update(verified=True)
    Path("ffn-output.json").write_text(json.dumps(r,allow_nan=False)+"\n")
