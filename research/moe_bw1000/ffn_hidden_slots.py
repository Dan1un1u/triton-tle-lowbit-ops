"""M128. Change one input/output placement of the unmodified hidden kernel.

Each arm sees the same W, codes and scaling steps. The planned displacements
(not pointers) are part of the report. Graph allocations are not timed.
"""
from pathlib import Path
import json

import torch
from bench_five import paired
from ffn_after_moe import testdata,view,call
from ffn_isa import inspect
from moe_next import binary_id

# Offsets in bytes, ordered as hidden input, skip, gamma, result, residual.
SLOTS={"adjacent":(0,0,0,0,0),"x":(512,0,0,0,0),"skip":(0,512,0,0,0),
       "gamma":(0,0,512,0,0),"out":(0,0,0,512,0),"res":(0,0,0,0,512),
       "apart":(512,1024,1536,2048,2560),"apart_rev":(2560,2048,1536,1024,512),
       "page":(4096,8192,12288,16384,20480),"repeat":(0,0,0,0,0)}


def place(slot,value,delta,read):
    assert slot.dtype==torch.uint8 and value.element_size() in (2,4)
    i=(65536-slot.data_ptr()%65536)%65536+delta
    dst=slot[i:i+value.numel()*value.element_size()].view(value.dtype).view_as(value)
    assert dst.data_ptr()%65536==delta
    if read: dst.copy_(value)
    else: dst.fill_(float("nan"))
    return dst


def study(cases,r,args):
    from ffn_prefill_router import mismatch
    rows,real=testdata(cases)
    r.update(control="adjacent",diagnostic=True,offsets=SLOTS,production=real,us_per_layer={})
    # Two independent banks reverse the allocation order. One buffer has
    # 128 KiB, so all shifts and full vectors remain within their own span.
    bank=torch.empty((2,len(SLOTS),47,5,131072),device="cuda",dtype=torch.uint8)
    r["scratch"]=bank.numel()*bank.element_size()
    for t,index in ((0,0),(126,1)):
        order=list(SLOTS) if index==0 else list(SLOTS)[::-1]
        inputs={}
        truth=tuple(d[k][t:t+1] for d in rows.values() for k in ("proj","rout"))
        for a,k in enumerate(order):
            values=inputs[k]=[]
            for j,d in enumerate(rows.values()):
                x,s,g,w,u,other=view(d,t)
                xs=(x,s,g,d["proj"][t:t+1],d["rout"][t:t+1])
                x,s,g,y,z=tuple(place(bank[index,a,j,q],v,SLOTS[k][q],q<3)
                                for q,v in enumerate(xs))
                values.append(((x,s,g,w,u,other),y,z))
        def replay(k,see=None):
            result=[]
            for d,out,res in inputs[k]:
                result.extend(call(d,"s296",out_buffer=out,res_buffer=res,record=see))
            return tuple(result)
        def equal(q):
            assert len(q)==len(truth)==94
            return sum(mismatch(y,z) for y,z in zip(q,truth,strict=True))
        for k in order:
            objs=[]
            assert equal(replay(k,objs))==0 and len(objs)==47
            assert all(a is objs[0] for a in objs)
            tag=binary_id(objs[0])
            assert r["binaries"].setdefault("s296",tag)==tag
            assert tag["sha256"]==real["hash"]
            if tag["sha256"] not in r["isa"]: r["isa"][tag["sha256"]]=inspect(objs[0])
            for d,out,res in inputs[k]:
                out.fill_(float("nan"))
                res.fill_(float("nan"))
        trial,obs=paired({k:lambda key=k:replay(key) for k in order},
                         rounds=r["rounds"],burst=args.burst)
        checks={k:equal(y) for k,y in obs.items()}
        assert not any(checks.values())
        r["tests"].append(dict(site=t,hidden=trial,checks=checks))
        r["us_per_layer"][t]={n:v/47 for n,v in trial["median_us"].items()}
        print("M128",t,r["us_per_layer"][t],flush=True)
    r["verified"]=True
    Path("ffn-slots.json").write_text(json.dumps(r,allow_nan=False)+"\n")
