"""M176. Explore independent subtrees in Decode, including the cost of
consuming them in the *next* fused RMSNorm and QKV. No model dispatch.
"""
import ctypes as ct
import json
from pathlib import Path
import torch
from bench_five import paired
from ffn_after_moe import testdata,view,call,_after_moe
from ffn_native import sha,library
from ffn_decode import gate
from ffn_epilogue import dispatch
from ffn_shared_dw import panel,recover
from ffn_router import launch,bitdiff
from ffn_isa import inspect
from moe_next import binary_id


def fragments(v,n):
    """S296 balanced FP32 tree. The last add and factor stay at the receiver."""
    if n==8: return torch.stack([v[t] for t in (0,2,1,3,4,6,5,7)])
    assert n in (2,4)
    z=fragments(v,n*2)
    return z[::2]+z[1::2]


def probe(cases,rows,old,fused,tail,ref,parts,r,args,prior):
    bank,origin=testdata(cases)
    assert prior["bus"]==r["bus"] and prior["gate"]==10 and prior["tail"]==64
    def load_control(name,fn):
        lib=Path("prior_"+name+".so")
        assert sha(lib)==prior["libraries"][name]
        q=getattr(ct.CDLL(str(lib.resolve())),name)
        q.argtypes,q.restype=fn.argtypes,fn.restype
        return q
    normal=load_control("ffn_rank",fused)
    cal=load_control("ffn_tail",tail)
    obj=library("ffn_tail")[0].ffn_planes
    obj.restype=ct.c_int
    obj.argtypes=[ct.c_void_p]*8+[ct.c_int,ct.c_void_p]
    p16={i:panel(rows[i,0]["dw"],60) for i in (0,12,24)}
    assert all(torch.equal(recover(q,60),rows[i,0]["dw"]) for i,q in p16.items())
    inputs={k:dict(d,dw=p16[k[0]]) for k,d in rows.items() if k[0] in p16}
    assert len(inputs)==381
    tkeys=[(ly,s) for s in (0,43,86,126) for ly in (0,12,24)]
    label=dict(prior=1,control=1,mirror=1,two=2,four=4,eight=8)
    stamp={}
    def front(i):
        d=inputs[i]
        _,res,c,s,z=launch(d["norm_x"],d["residual"],d["gamma"],d["router_w"],"early_finite")
        return gate(d,10,normal,(c,s,z)),res
    def send(i,mode,triple=None,check=False):
        d=inputs[i]
        n=label[mode]
        if n==1: return dispatch(old,cal if mode=="prior" else tail,d,64,check,triple=triple)
        g,ids,p=triple or (d["gates"],d["ids"],d["prob"])
        y=g.new_empty((n,2048),dtype=torch.float32)
        q=g.new_empty((8,768),dtype=torch.int8) if check else None
        s=g.new_empty((8,),dtype=torch.float32) if check else None
        arrays=(g,d["dw"],d["dws"],ids,p,y,q,s)
        rc=obj(*(a.data_ptr() if a is not None else None for a in arrays),n,torch.cuda.current_stream().cuda_stream)
        if rc: raise RuntimeError(f"partial tree rejected {rc}")
        return (y,q,s) if check else y
    def receive(i,mode,partial,res,check=False,record=False):
        d=bank[i[0]+1]
        case=(partial,res,d["gamma"],d["w"],d["ws"],{})
        ptr=[] if record and not check else None
        if label[mode]==1:
            z=call(case,"mirror" if mode=="mirror" else "s296",check,record=ptr)
            if ptr is not None: stamp[mode]=ptr[0]
            return z
        out=res.new_empty((1,5120))
        skip=torch.empty_like(res)
        q=torch.empty_like(skip,dtype=torch.int8) if check else None
        s=res.new_empty((1,),dtype=torch.float32) if check else None
        k=_after_moe[(320,)](*case[:5],out,skip,q,s,16,0,False,0,label[mode],inputs[i]["factor"],
                            num_warps=4,num_stages=1,enable_fp_fusion=False)
        if ptr is not None: stamp[mode]=k
        return (out,skip,q,s) if check else (out,skip)
    def chain(i,key,whole):
        if whole: tr,res=front(i)
        else: tr,res=None,bank[i[0]+1]["res"][i[1]:i[1]+1]
        return receive(i,key,send(i,key,tr),res)
    checks=("partial","code","scale","output","skip","hidden_code","hidden_scale",
            "real_output","real_skip")
    delta={key:torch.zeros(len(checks),dtype=torch.long,device="cuda") for key in label}
    common=torch.zeros(8,dtype=torch.long,device="cuda")
    def check(dst,lhs,rhs):
        for j,(a,b) in enumerate(zip(lhs,rhs,strict=True)):
            assert a.shape==b.shape and a.dtype==b.dtype,(j,a.shape,b.shape)
            dst[j]+=bitdiff(a,b)
    saved={}
    for i,d in inputs.items():
        layer,t=i
        h=bank[layer+1]
        case=view(h,t)
        want=call(case,"s296",True)
        truth=(h["proj"][t:t+1],h["rout"][t:t+1])
        tr,res=front(i)
        check(common,(*tr,res,d["output"],ref[i][0],*want[:2]),
              (d["gates"],d["ids"],d["prob"],case[1],case[0],case[0],*truth))
        for key,n in label.items():
            y,q,s=send(i,key,tr,True)
            v=receive(i,key,y,res,True)
            full=receive(i,key,send(i,key,tr),res,record=key not in stamp)
            expected=ref[i][0] if n==1 else fragments(parts[i],n)
            check(delta[key],(y,q,s,*v,*full),(expected,*ref[i][1:],*want,*truth))
            if i in tkeys: saved[i,key]=(expected,res,*truth)
    r.update(comparison=checks,matched_inputs=common.tolist(),prior_compact=prior,
             layers=[0,12,24],steps=127,planes=label,per_call_bytes={
                k:4096 if n==1 else n*8192 for k,n in label.items()})
    assert not any(r["matched_inputs"]),r["matched_inputs"]
    for key,h in stamp.items():
        r["checks"][key]=delta[key].tolist()
        r["binaries"][key]=binary_id(h)
        r["isa"][binary_id(h)["sha256"]]=inspect(h)
    assert r["binaries"]["prior"]["sha256"]==origin["hash"]
    enabled=[k for k in label if not any(r["checks"][k])]
    r["enabled"]=enabled
    def save():
        Path("ffn-planes.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    save()
    assert {"prior","control","mirror"}<=set(enabled) and len(enabled)>3,r["checks"]
    for name,func in (("tail",lambda i,k:send(i,k)),
                      ("next",lambda i,k:receive(i,k,*saved[i,k][:2])),
                      ("tail_next",lambda i,k:chain(i,k,False)),
                      ("whole",lambda i,k:chain(i,k,True))):
        def run(k):
            if name=="tail": return tuple(func(i,k) for i in tkeys)
            return tuple(t for i in tkeys for t in func(i,k))
        time,batch=paired({k:lambda k=k:run(k) for k in enabled},rounds=r["rounds"],burst=args.burst)
        for k,out_tensors in batch.items():
            values=out_tensors if name=="tail" else zip(out_tensors[::2],out_tensors[1::2],strict=True)
            for i,out in zip(tkeys,values,strict=True):
                v=saved[i,k]
                if name=="tail": assert not bitdiff(out,v[0]).item()
                else: assert all(not bitdiff(a,b).item() for a,b in zip(out,v[2:],strict=True))
        time["us_per_layer"]={k:v/len(tkeys) for k,v in time["median_us"].items()}
        r["times"][name]=time
        print("M176",name,time["us_per_layer"],flush=True)
        save()
    r["verified"]=True
    save()
