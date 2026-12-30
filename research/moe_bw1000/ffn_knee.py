"""M254. Test whether arithmetic and address-order savings persist at fixed residency.

The artificial contiguous control is an upper-bound experiment only. It
pays no row-placement cost. All timings compare identical output addresses.
"""
import json
from pathlib import Path
import torch

from bench_five import paired
from ffn_norm_exit import _post,_joint,_merged_norm,_rmsnorm_pitch,probe
from ffn_budget import retain
from ffn_post import inputs
from ffn_isa import inspect
from moe_next import binary_id


def study(paths,r,args,load):
    r.update(stage="M254",diagnostic=True,grid=probe(),same_output=True)
    assert not r["grid"]["2"]["mismatch"]
    for path in paths:
        d=load(path)
        row=dict(site=d["call"],exact=True)
        for name in (["post","joint"] if "next_gamma" in d else ["post"]):
            post=name=="post"
            x,skip,g,_=inputs(d)
            code=torch.empty(8192,2112 if post else 2048,device="cuda",dtype=torch.int8)
            scale=torch.empty(8192,device="cuda",dtype=torch.float32)
            residual=torch.empty_like(x)
            y=torch.empty_like(x)
            opt=dict(num_warps=4,enable_fp_fusion=False)
            if post:
                p=(x,skip,g,code,scale,residual,y)
                actual=(code[:,:2048],scale,residual,y)
                choices=(_rmsnorm_pitch,_post)
                flags=((2048,1.e-6,2112),(2,))
                sources={"":p}
            else:
                p=(d["down"],d["weights"],d["inverse"],d["skip"],d["next_gamma"],residual,code,scale,d["factor"])
                actual=(code,scale,residual)
                choices=(_merged_norm,_joint)
                flags=((6,True),(2,))
                opt["num_stages"]=1
                original=d["inverse"]
                linear=torch.arange(original.numel(),device="cuda",dtype=original.dtype)
                perm=original.reshape(-1)
                assert torch.equal(perm.sort().values,linear)
                gathered=d["down"].index_select(0,perm.long()).contiguous()
                sources={"":p,"_preordered":(gathered,p[1],linear.reshape_as(original),*p[3:])}
            choices[0][(8192,)](*p,*flags[0],**opt)
            ref=[v.clone() for v in actual]
            if post:
                assert torch.equal(ref[0],d["x"]) and torch.equal(ref[1],d["xs"].reshape(-1))
            def same():
                assert all(torch.equal(z.view(torch.uint8),old.view(torch.uint8))
                           for z,old in zip(actual,ref))
            def invoke(f,a):
                f(*a)
                return actual
            calls={}
            for program,jit,tail in zip(("original","single"),choices,flags,strict=True):
                for suffix,params in sources.items():
                    a=params+tail
                    base=jit.warmup(*a,grid=(8192,1,1),**opt)
                    base[(8192,1,1)]
                    assert base.metadata.shared==16 and not base.n_spills
                    for tag,ld in (("",16),("_four",16384)):
                        key=program+tag+suffix
                        k,f=retain(base,ld,8192)
                        assert k.function==base.function and k.packed_metadata==(4,1,ld)
                        info=r["isa"].setdefault(name,{})
                        if key not in info:
                            out=inspect(k)
                            assert out["limit"]["blocks_per_cu"]==(8 if ld==16 else 4)
                            info[key]=out
                        else:assert info[key]["sha256"]==binary_id(base)["sha256"]
                        for v in actual:v.fill_(-128 if v.dtype==torch.int8 else float("nan"))
                        calls[key]=lambda f=f,a=a:invoke(f,a)
                        calls[key]()
                        same()
            row[name]=paired(calls,rounds=r["rounds"],burst=args.burst)[0]
            same()
            print("M254",d["call"],name,row[name]["median_us"],flush=True)
            del choices,sources,ref,calls,actual
            if not post:del gathered
        r["tests"].append(row)
    r["verified"]=True
    with Path("ffn-knee.json").open("x") as f:json.dump(r,f,allow_nan=False)
