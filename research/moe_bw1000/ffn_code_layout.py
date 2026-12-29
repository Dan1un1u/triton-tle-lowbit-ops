"""M88. Keep one exact whole-row code and change how Down consumes it.

The producer is timed too. Q128 columns of the activation and weight panel
are separately switchable. The only weight packing here is at load time.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl

from portable.swiglu import _swiglu_round_codes
from bench_five import paired
from ffn_isa import inspect
from moe_next import binary_id
from ffn_native import bucket
from ffn_candidate import mapped,project,restore
from ffn_shared_dw import panel,down
import ffn_ops as ops


@triton.jit
def _emit(H,C,S,A:tl.constexpr):
    row=tl.program_id(0)*16+tl.arange(0,16)
    col=tl.arange(0,1024)
    good=col[None,:]<768
    y=tl.load(H+row[:,None]*768+col[None,:],good,0).to(tl.float32)
    scale=tl.max(tl.abs(y),axis=1)*(1./127.)
    safe=tl.where(scale>0.,scale,1.)
    inv=1./safe
    est=y*inv[:,None]
    z=tl.fma(tl.fma(-est,safe[:,None],y),inv[:,None],est)
    if A==0:
        ix=row[:,None]*832+col[None,:]
    else:
        base=(row//A)*(A*768)+(row%A)*128
        ix=base[:,None]+(col//128*(128*A)+col%128)[None,:]
    tl.store(C+ix,_swiglu_round_codes(z),good)
    tl.store(S+row,scale)


def encode(h,a,ptr=None):
    if a==1: return ops.encode(h,ptr)
    codes=h.new_empty((65536,832 if a==0 else 768),dtype=torch.int8)
    scale=h.new_empty(65536,dtype=torch.float32)
    k=_emit[(4096,)](h,codes,scale,a,num_warps=4,num_stages=1,enable_fp_fusion=False)
    if ptr is not None: ptr["encode"]=k
    return codes,scale


def recover(x,a):
    if not a: return x[:,:768]
    return x.view(65536//a,6,a,128).transpose(1,2).reshape(65536,768)


def study(paths,r,args,load,oracle,check):
    arms={"tier61":(1,18)}
    arms.update({f"a{a}_w{w}":(a,w) for w in (18,21) for a in (1,0,16,128,65536)})
    r.update(layouts=arms,meaning="A x K128 placement at encoding, no extra cast. A=0 means 64B pad.")
    def save(): Path("ffn-code-layout.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        expected=oracle(d)
        meta=mapped(ops.maps(d["counts"]),"tier61")
        h=project(d,meta,"tier61")
        ws={18:d["dw"],21:panel(d["dw"],21)}
        ready={a:encode(h,a) for a,w in arms.values()}
        row=dict(site=d["call"],checks={})
        def tile(n,x,s,m,ptr=None):
            a,w=arms[n]
            if n=="tier61":
                return restore(x,s,d["dw"],d["dws"],m,n,ptr)
            return down(x,ws[w],s,d["dws"],m[2],w,ptr,a)

        def chain(n,ptr=None):
            a,w=arms[n]
            order,cnt,inv,*maps=bucket(d["ids"],2)
            y=project(dict(d,order=order),maps,"tier61")
            c,s=encode(y,a,ptr)
            z=tile(n,c,s,maps,ptr)
            return c,s,z,ops.merge(z,d["weights"],inv,d["factor"])

        def test(n,t):
            c,s,z,y=t
            a,w=arms[n]
            chk=check(d,expected,(recover(c,a),s,z,y))
            assert chk["ok"] and chk["exact"],chk
            assert torch.equal(z.view(torch.int16),d["down"].view(torch.int16))
            return chk

        for n,(a,w) in arms.items():
            ptr={}
            row["checks"][n]=test(n,chain(n,ptr))
            if not a:
                for val in (-128,127):
                    ready[a][0][:,768:].fill_(val)
                    assert torch.equal(tile(n,*ready[a],meta).view(torch.int16),d["down"].view(torch.int16))
            for key,obj in ptr.items():
                k=binary_id(obj)
                assert r["binaries"].setdefault(n+"_"+key,k)==k
                if k["sha256"] not in r["isa"]: r["isa"][k["sha256"]]=inspect(obj)
        def actual(n,fn):
            values=fn(n)
            if isinstance(values,tuple) and arms[n][0]==0:
                # Compare all logical bytes on both sides of graph capture.
                # Unwritten padding is intentionally varied in the poison
                # test above, not read here or zeroed in the timed graph.
                return values[0][:,:768],*values[1:]
            return values
        for name,fn in (("encode",lambda n:encode(h,arms[n][0])),
                        ("down",lambda n:tile(n,*ready[arms[n][0]],meta)),
                        ("encode_down",lambda n:tile(n,*encode(h,arms[n][0]),meta)),
                        ("from_topk",chain)):
            dt,values=paired({n:lambda case=n:actual(case,fn) for n in arms},rounds=r["rounds"],burst=args.burst)
            for n,v in values.items():
                if name=="from_topk":
                    assert test(n,v)==row["checks"][n]
                elif name=="encode":
                    assert torch.equal(recover(v[0],arms[n][0]),d["mid"]) and torch.equal(v[1],d["scale"])
                else:
                    assert torch.equal(v.view(torch.int16),d["down"].view(torch.int16))
            print("M88",d["call"],name,dt["median_us"],flush=True)
            row[name]=dt
            del values,v
        r["tests"].append(row)
        save()
        del d,ready,ws,h,expected
    r["verified"]=True
    save()
