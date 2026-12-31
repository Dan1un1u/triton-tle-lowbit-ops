"""M247. Bracket each gfx936 wave on identical, verified inputs.

This lab path is never used by the end-to-end runner. Intervals include
waits, exclude work after the last sample, and change the observed program.
"""
from copy import copy
import ctypes as ct
import json
from pathlib import Path

import torch
from triton.compiler.compiler import make_backend

from bench_five import paired
from ffn_candidate import project,mapped,restore
from ffn_dw_live import pack_checked
from ffn_pitch import normalize
from ffn_residency import Program,P
from ffn_step_device import coded
from ffn_isa import inspect
from ffn_wave_clock import placement,tag
from ffn_compiler_ab import code_hash
from mix_norm import _merged_norm
import ffn_ops as ops


def observe(base,slots):
    model=base.metadata
    assert model.target.arch=="gfx936" and model.target.warp_size==64
    assert not getattr(model,"global_scratch_size",0)
    asm,proof=tag(base.asm["amdgcn"],slots,model.num_warps)
    backend=make_backend(model.target)
    options=backend.parse_options(model._asdict())
    raw=backend.make_hsaco(asm,model._asdict(),options)
    h=copy(base)
    h.asm=dict(base.asm,amdgcn=asm,hsaco=raw)
    h.kernel=raw
    h.hash=proof["instrumented"]
    h.module=h.function=h._run=None
    h[(1,1,1)]
    assert h.n_spills==base.n_spills==0 and h.n_regs==base.n_regs
    assert code_hash(raw)!=code_hash(base.asm["hsaco"])
    return h,proof


def entry(mod,lds,address):
    mod.launch(lds)
    args=[P(q.data_ptr()) for q in (*mod.inputs,*mod.outputs)]+[P(address),P()]
    ptr=(P*len(args))(*(ct.addressof(t) for t in args))
    def fire():
        assert args
        mod.call("hipModuleLaunchKernel",mod.fn,mod.n,1,1,mod.threads,1,1,lds,
                 P(torch.cuda.current_stream().cuda_stream),ptr,P())
        return tuple(mod.outputs)
    return fire


def sample(key,base,n,inputs,ref,r,args):
    h,info=observe(base,len(inputs)+len(ref))
    if key not in r["objects"]:
        Path("wave-"+key+".s").write_text(h.asm["amdgcn"])
    record=dict(stock=inspect(base),probe=inspect(h),delta=info)
    assert record["stock"]["limit"]==record["probe"]["limit"]
    assert r["objects"].setdefault(key,record)==record
    cu=r["device"]["multi_processor_count"]
    waves=h.metadata.num_warps
    from ffn_wave_clock import active_limit
    active=n*waves
    if key in ("gate","down"):
        active=active_limit(inputs[-1].tolist(),6 if key=="gate" else 8,waves)
    dst=[torch.empty_like(y) for y in ref]
    def same():
        for y,expected in zip(dst,ref,strict=True):
            if key=="post" and y.dtype==torch.int8:
                y=y[:,:2048]
                expected=expected[:,:2048]
            assert torch.equal(y.view(torch.uint8),expected.view(torch.uint8)),key

    stamp=torch.full((n*waves+128,4),-1,device="cuda",dtype=torch.int64)
    mark=stamp[64:-64]
    assert mark.is_contiguous() and mark.data_ptr()%16==0
    a=Program(base,n,inputs,dst)
    b=Program(h,n,inputs,dst)
    try:
        sizes=[h.metadata.shared]+([36864] if waves==8 else [16384,20480,32768])
        events={}
        for v in sizes:
            events["normal_"+str(v)]=entry(a,v,0)
            events["probe_"+str(v)]=entry(b,v,mark.data_ptr())
        assert a.limits==b.limits
        for f in events.values():
            for y in dst:y.zero_()
            f()
            same()
        timing,_=paired(events,rounds=r["rounds"],burst=args.burst)
        same()
        intervals={str(v):[] for v in sizes}
        for turn in range(7):
            for v in (sizes if turn%2==0 else reversed(sizes)):
                mark.fill_(-1)
                events["probe_"+str(v)]()
                data=mark.tolist()
                assert torch.all(stamp[:64]==-1) and torch.all(stamp[-64:]==-1)
                malformed=[i for i,(lo,hi,_,_) in enumerate(data)
                           if lo<=0 or hi<lo or (i<active and hi==lo)]
                if malformed:
                    with open("invalid-wave.json","x") as f:
                        json.dump(dict(key=key,n=n,size=v,turn=turn,waves=waves,rows=data),f)
                    print("Invalid clocks",key,n,v,turn,len(malformed),
                          [(i,data[i][:2])for i in malformed[:5]],flush=True)
                    raise ValueError("wave timestamps are missing or out of order")
                result=placement(data,cu,waves,a.limits[str(v)]["waves"],
                     r["device"]["max_threads_per_multi_processor"]//64,v,r["device"]["shared_memory_per_block"],
                     inactive_after=active)
                if not turn:
                    print("bracket",key,v,result,flush=True)
                intervals[str(v)].append(result)
        same()
        print("M247",key,"time",timing["median_us"],
              "observed",[(k,round(t[0]["mean"],2)) for k,t in intervals.items()],flush=True)
        return dict(launches=timing,limits=a.limits,intervals=intervals,exact=True,guard_words=512)
    finally:
        a.close()
        b.close()


def study(paths,r,args,load,oracle,check,*,observer=sample):
    from ffn_recipe import PITCH
    from ffn_encoder_live import NEW
    from moe_next import binary_id
    assert args.burst==3 and r["rounds"]>=19
    assert r["arms"][-1]=="p_duet" and PITCH["p_duet"]==2112
    r.update(stage="M247",objects={},diagnostic=True)
    for path in paths:
        d=load(path)
        ptr={}
        row=dict(site=d["call"])
        post=(d["post_x"],d["post_res"],d["post_gamma"])
        v,u,(x,s)=normalize(*post,2112,ptr)
        assert torch.equal(x[:,:2048],d["x"]) and torch.equal(s,d["xs"].reshape(-1))
        row["post"]=observer("post",ptr["rms"],8192,post,[x,s,u,v],r,args)
        a=dict(d,x=x[:,:2048],xs=s,dw=pack_checked(d["dw"],60))
        seq=mapped(ops.maps(d["counts"]),"p_u1")
        h=project(a,seq,"p_duet",ptr)
        c,t=coded(h,"guarded",ptr)
        assert binary_id(ptr["guarded"])==NEW
        y=restore(c,t,a["dw"],a["dws"],seq,"p_duet",ptr)
        z=ops.merge(y,d["weights"],d["inverse"],d["factor"])
        err=check(d,oracle(d),(c,t,y,z))
        assert err["exact"] and err["ok"]
        row["correct"]=err
        row["gate"]=observer("gate",ptr["gate"],639*6,
             [a[i] for i in ("x","w","xs","ws","order")]+[seq[2]],[h],r,args)
        row["encode"]=observer("encode",ptr["guarded"],4096,[h],[c,t],r,args)
        row["down"]=observer("down",ptr["down"],639*8,[c,a["dw"],t,a["dws"],seq[2]],[y],r,args)
        if "next_gamma" in d:
            values=(y,d["weights"],d["inverse"],d["skip"],d["next_gamma"])
            dst=[torch.empty_like(u),torch.empty((8192,2048),device="cuda",dtype=torch.int8),
                 torch.empty_like(s)]
            k=_merged_norm[(8192,)](*values,*dst,d["factor"],6,True,num_stages=1,
                                      num_warps=4,enable_fp_fusion=False)
            row["joint"]=observer("joint",k,8192,values,dst,r,args)
            del values,dst
        r["tests"].append(row)
        del x,s,u,v,d,a,h,c,t,y,z,ptr
    r["verified"]=True
    if observer is sample:
        with Path("ffn-wave-time.json").open("x") as f:json.dump(r,f,allow_nan=False)
