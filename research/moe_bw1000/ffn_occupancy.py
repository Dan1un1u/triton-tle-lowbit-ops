"""M246. Vary only packed dynamic LDS on the production Triton launch ABI.

Copy metadata, not the image. No edits to the shared compiler cache.
The driver limit bounds resident work, it is not a measured occupancy.
"""
from copy import copy
from functools import lru_cache
from pathlib import Path
import json

import torch
from triton.compiler.compiler import make_backend
from ffn_isa import inspect,occupancy
from bench_five import paired
from ffn_pitch import _rmsnorm_pitch
from ffn_step_device import _stored
from ffn_post import inputs
from mix_norm import _merged_norm
from moe_next import binary_id
from ffn_pitch_live import prepare
from ffn_dw_live import pack_checked
from ffn_candidate import project,mapped,restore
from ffn_native import bucket
from ffn_recipe import layout
import ffn_ops as ops

VARIANTS={"normal":0,"four":16384,"three":20480,"two":32768}
ARM="p_duet"


@lru_cache(maxsize=32)
def retain(base,request,blocks):
    assert not torch.cuda.is_current_stream_capturing()
    m=base.metadata
    assert m.target.arch=="gfx936" and m.target.warp_size==64 and m.num_warps==4 and m.num_ctas==1
    assert not getattr(m,"global_scratch_size",0)
    backend=make_backend(m.target)
    assert tuple(base.packed_metadata)==(4,1,m.shared)==backend.pack_metadata(m)
    k=copy(base)
    if request:
        assert m.shared<=request<=65536
        k.metadata=m._replace(shared=request)
        k.packed_metadata=backend.pack_metadata(k.metadata)
    assert k.packed_metadata==(4,1,request or m.shared)
    fn=k[(blocks,1,1)]
    assert base.metadata==m and base.packed_metadata==(4,1,m.shared)
    assert base.asm["hsaco"]==k.kernel and k.n_spills==0
    return k,fn


def wrap(f,args,num,stages=0):
    kwargs=dict(grid=(num,1,1),num_warps=4,enable_fp_fusion=False)
    if stages:kwargs["num_stages"]=stages
    return f.warmup(*args,**kwargs)


def table(base,num,name,report):
    base[(num,1,1)]
    handles={k:retain(base,v,num) for k,v in VARIANTS.items()}
    identity=binary_id(base)
    assert report["binaries"].setdefault(name,identity)==identity
    if name not in report["isa"]:
        report["isa"][name]=inspect(base)
        report["limits"][name]={k:dict(shared=f.packed_metadata[2],
             **occupancy(f,256,f.packed_metadata[2])) for k,(f,run) in handles.items()}
    assert all(binary_id(f)==identity and f.function==base.function for f,_ in handles.values())
    return {k:h[1] for k,h in handles.items()}


def norm(d,row,report,args):
    for name in (["post","joint"] if "next_gamma" in d else ["post"]):
        x,skip,g,_=inputs(d)
        code=torch.empty(8192,2112 if name=="post" else 2048,device="cuda",dtype=torch.int8)
        scale=torch.empty(8192,device="cuda",dtype=torch.float32)
        residual=torch.empty_like(x)
        y=torch.empty_like(x)
        if name=="post":
            params=(x,skip,g,code,scale,residual,y,2048,1.e-6,2112)
            actual=(code[:,:2048],scale,residual,y)
            normal=_rmsnorm_pitch[(8192,)](*params,num_warps=4,enable_fp_fusion=False)
        else:
            params=(d["down"],d["weights"],d["inverse"],d["skip"],d["next_gamma"],residual,code,scale,d["factor"],6,True)
            actual=(code,scale,residual)
            normal=_merged_norm[(8192,)](*params,num_warps=4,num_stages=1,enable_fp_fusion=False)
        ref=[z.clone() for z in actual]
        if name=="post":
            assert torch.equal(ref[0],d["x"]) and torch.equal(ref[1],d["xs"].reshape(-1))
        fs=table(normal,8192,name,report)
        def launch(k):
            fs[k](*params)
            return actual
        def same():
            return all(torch.equal(z.view(torch.uint8),old.view(torch.uint8)) for z,old in zip(actual,ref))
        for k in fs:
            for z in actual:z.fill_(-128 if z.dtype==torch.int8 else float("nan"))
            launch(k)
            assert same()
        row[name]=paired({k:lambda k=k:launch(k) for k in fs},
                          rounds=report["rounds"],burst=args.burst)[0]
        assert same()
        print("M246",d["call"],name,row[name]["median_us"],flush=True)


def study(paths,r,args,load,oracle,check):
    from ffn_encoder_live import NEW
    assert args.burst==3 and args.down_schedule=="offset5" and r["rounds"]>=21
    r.update(stage="M246",diagnostic=True,limits={},variants=list(VARIANTS))
    for path in paths:
        d=load(path)
        row=dict(site=d["call"],exact=True,checks={})
        norm(d,row,r,args)
        ref=oracle(d)
        a=prepare(d,"p_u1",{})
        a["dw"]=pack_checked(d["dw"],60)
        seq=mapped(ops.maps(d["counts"]),"p_u1")
        ptr={}
        h=project(a,seq,ARM,ptr)
        c=torch.empty_like(h,dtype=torch.int8)
        s=h.new_empty((65536,),dtype=torch.float32)
        obj=wrap(_stored,(h,c,s,16,True),4096,1)
        fs=table(obj,4096,"encode",r)
        assert binary_id(obj)==NEW
        def coded(prod,k):
            fs[k](prod,c,s,16,True)
            return c,s
        for k in fs:
            c.fill_(-128)
            s.fill_(float("nan"))
            coded(h,k)
            y=restore(c,s,a["dw"],a["dws"],seq,ARM,ptr)
            z=ops.merge(y,d["weights"],d["inverse"],d["factor"])
            err=check(d,ref,(c,s,y,z))
            assert err["exact"] and err["ok"],err
            row["checks"][k]=err
            del y,z
        for name in ["gate","down"]:
            assert r["binaries"].setdefault(name,binary_id(ptr[name]))==binary_id(ptr[name])
        def whole(k):
            order,_,inv,_,_,pack=bucket(d["ids"],layout(ARM,True))
            tile=(None,None,pack)
            prod=project(dict(a,order=order),tile,ARM)
            coded(prod,k)
            y=restore(c,s,a["dw"],a["dws"],tile,ARM)
            return ops.merge(y,d["weights"],inv,d["factor"])
        for name,call in (("encode",lambda k:coded(h,k)),("from_topk",whole)):
            rec,outs=paired({k:lambda k=k:call(k) for k in fs},rounds=r["rounds"],burst=args.burst)
            for k,v in outs.items():
                if name=="encode":
                    assert torch.equal(v[0],d["mid"]) and torch.equal(v[1],d["scale"])
                else:assert torch.equal(v.view(torch.int16),d["out"].view(torch.int16))
            row[name]=rec
            print("M246",d["call"],name,rec["median_us"],flush=True)
            del outs,v
        r["tests"].append(row)
        del h,a,d,ptr,ref
    r["verified"]=True
    with Path("ffn-occupancy.json").open("x") as f:json.dump(r,f,allow_nan=False)
