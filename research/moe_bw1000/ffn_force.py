"""Same-executable expert tail ablation.
Sign bit requests a full 128-row accumulation. Mathematical live row count,
IDs, scale, useful stores and CTA order remain invariant.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl

import ffn_candidate as cand
import ffn_ops as ops
from ffn_partial import _block
from ffn_isa import inspect
from moe_next import binary_id
from bench_five import paired


@triton.jit
def _guard(X,W,S,U,O,Desc,Y,G:tl.constexpr,WIDTH:tl.constexpr):
    parts:tl.constexpr=12 if G else 16
    tile=tl.program_id(0)//parts
    n=tl.program_id(0)%parts
    flag=tl.load(Desc+tile)
    t=flag&2147483647
    count=t>>23
    if count>0:
        if (flag<0)|(count>WIDTH):
            _block(X,W,S,U,O,Y,t,n,G,128)
        else:
            _block(X,W,S,U,O,Y,t,n,G,WIDTH)


def launch(d,words,gate,width,accelerate,save=None):
    assert words.dtype==torch.int32
    if gate:
        args=(d["x"],d["w"],d["xs"],d["ws"],d["order"])
        opt=dict(kpack=2) if accelerate else {}
    else:
        args=(d["mid"],d["dw"],d["scale"],d["dws"],d["mid"])
        opt=dict(sched_latency="mmac5-ds10" if accelerate else "mmac5-ds6")
    y=torch.empty((65536,768 if gate else 2048),dtype=torch.bfloat16,device=words.device)
    h=_guard[(ops.TILES*(12 if gate else 16),)](*args,words,y,gate,width,
               num_warps=4 if gate else 8,num_stages=2,enable_fp_fusion=False,**opt)
    if save is not None: save.append(h)
    return y


def study(paths,r,args,load,counts):
    r.update(diagnostic=True,raw=[])
    tail=counts.long()%128
    total=128*((counts.long()+127)//128).sum(1)
    r["whole_request"]={"useful":int(counts.sum()),"padded":int(total.sum())}
    for w in (16,32,64):
        delta=((tail>0)&(tail<=w)).sum(1)*(128-w)
        r["whole_request"][w]=dict(saved=int(delta.sum()),sites=int((delta>0).sum()),
                              by_chunk=delta.reshape(4,48).sum(1).tolist())
    for path in paths:
        d=load(path)
        ref=ops.maps(d["counts"])
        meta=cand.mapped(ref,"px27")
        packet=meta[-1]
        n=packet>>23
        padded=packet.bitwise_or(-2147483648)
        assert torch.equal(padded.bitwise_and(2147483647),packet)
        stats=dict(site=d["call"],checks={})
        for op in ("gate","down"):
            g=op=="gate"
            truth=ops.gate(d,ref) if g else d["down"]
            calls={}
            for w in (64,32):
                for faster in (False,True):
                    tag=op+str(w)+("_scheduled" if faster else "")
                    handles=[]
                    for bit,word in [("full",padded),("short",packet)]:
                        z=launch(d,word,g,w,faster,handles)
                        assert torch.equal(z.view(torch.int16),truth.view(torch.int16))
                        calls[tag+"_"+bit]=lambda a=word,b=w,c=faster:launch(d,a,g,b,c)
                        del z
                    assert handles[0] is handles[1]
                    b=binary_id(handles[0])
                    assert r["binaries"].setdefault(tag,b)==b
                    if b["sha256"] not in r["isa"]:
                        r["isa"][b["sha256"]]=inspect(handles[0])
                    stats["checks"][tag]=dict(exact=True,active=int((n>0).sum()),
                             saved_rows=int(((n>0)&(n<=w)).sum())*(128-w))
            rec,out=paired(calls,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(y.view(torch.int16),truth.view(torch.int16)) for y in out.values())
            del truth,out
            stats[op]=rec
            print("M42",d["call"],op,rec["median_us"],flush=True)
        r["tests"].append(stats)
        del d
    r["verified"]=True
    del r["raw"]
    Path("ffn-force.json").write_text(json.dumps(r,allow_nan=False)+"\n")
