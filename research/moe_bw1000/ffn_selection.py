"""M141. All eight exact scores, deterministic expert order, and stable scatter."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import json

import torch
from ffn_native import bucket,library
from ffn_prefill_router import select,mismatch
from bench_five import paired


@lru_cache(maxsize=1)
def built():
    lib,code=library("ffn_top8")
    fn=lib.ffn_select8
    fn.argtypes=[ct.c_void_p]*11+[ct.c_int]
    fn.restype=ct.c_int
    return fn,code


def execute(x,k,all_maps):
    assert x.shape==(8192,128) and x.dtype==torch.bfloat16 and x.is_contiguous()
    if k<0:
        w,i=select(x)
        return (w,i,*bucket(i,2)) if all_maps else (w,i)
    fn,_=built()
    assert 0<=k<12 and (k<8 or all_maps)
    ids=x.new_empty((8192,8),dtype=torch.int32)
    mass=x.new_empty((8192,8),dtype=torch.float32)
    args=[torch.cuda.current_stream().cuda_stream,x.data_ptr(),mass.data_ptr(),ids.data_ptr()]
    if k>=8:
        arena=ids.new_empty((81920,))
        counts,ends,tiles=ids.new_empty((3,128)).unbind()
        owners=ids.new_empty((639,))
        order=ids.new_empty((65536,),dtype=torch.int64)
        inverse=ids.new_empty((65536,))
        args.extend(a.data_ptr() for a in (arena,counts,ends,tiles,owners,order,inverse))
    else:
        args+=[None]*7
    status=fn(*args,k)
    if status: raise RuntimeError("select8 launch",status)
    if k>=8:
        return mass,ids,order,counts,inverse,ends,tiles,owners
    return (mass,ids,*bucket(ids,2)) if all_maps else (mass,ids)


def differences(a,b):
    out=[]
    for x,y in zip(a,b,strict=True):
        assert x.shape==y.shape and x.dtype==y.dtype
        out.append(mismatch(x,y) if x.is_floating_point() else int((x!=y).sum()))
    return out


def study(paths,r,args,load):
    _,r["select_binary"]=built()
    r.update(control="aiter",grid={},tests=[],verified=False)
    def save():
        Path("ffn-top8.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    def check(x,label):
        assert bool(torch.isfinite(x).all())
        ref=execute(x,-1,True)
        errors=r["grid"][label]={}
        for k in range(12):
            v=execute(x,k,True)
            errors[k]=dict(diff=differences(v,ref),max_abs=float((v[0]-ref[0]).abs().amax()))
        save()
        print(label,"mass and id",[(k,z["diff"][:2]) for k,z in errors.items()],flush=True)
        return ref
    # Include repeated logits, signed zeros and sharp but finite rows.
    q=torch.arange(8192*128,device="cuda",dtype=torch.int32).reshape(8192,128)
    table=((q%127)-63).to(torch.bfloat16)
    table[0::4]=0.
    table[0::4,1::2]=-0.
    table[1::4]=(table[1::4]%7)
    table[2::4]=table[2::4]*8
    table[3::4]=table[3::4]*(1./32.)
    check(table,"edge")
    del q,table
    for path in paths:
        d=load(path)
        z=check(d["logits"],str(d["call"]))
        assert not any(differences(z[:2],(d["weights"],d["ids"])))
        assert torch.equal(z[2],d["order"]) and torch.equal(z[4],d["inverse"])
        del z,d
    good=[k for k in range(12) if all(not any(t[k]["diff"]) for t in r["grid"].values())]
    r["exact"]=good
    # Keep diagnostics for mismatch; only exact methods are timed against AITER.
    if not good:
        save()
        return
    for path in paths:
        d=load(path)
        x=d["logits"]
        rec=dict(site=d["call"],checks={})
        for key,both in (("top8",False),("to_packet",True)):
            options=[-1]+[k for k in good if both or k<8]
            if len(options)<2: continue
            functions={str(k) if k>=0 else "aiter":lambda i=k:execute(x,i,both)
                       for k in options}
            t,outputs=paired(functions,rounds=r["rounds"],burst=args.burst)
            assert all(not any(differences(v,outputs["aiter"])) for v in outputs.values())
            rec[key]=t
            print("M141",rec["site"],key,t["median_us"],flush=True)
        r["tests"].append(rec)
        del d,x
    r["verified"]=True
    save()

def edge_proof():
    """Untimed, independent of the natural test sets and graph pool."""
    j=torch.arange(8192*128,dtype=torch.int32,device="cuda").reshape(8192,128)
    row,idx=j//128,j%128
    shared=(idx*43+17)%128
    # IDs include 0 and 127. Force all traffic onto the same eight
    # experts, move the cutoff through ties, and then make every tile full.
    cases={"concentrated":torch.where(shared<8,32,-32),
           "rotating":((shared+row)%128)//9-7,
           "ties":torch.where(idx<9,0,-2),
           "balanced":((idx*29+row)%128)-64,
           "wide":((j*41+row)%257-128)*4}
    result={}
    for key,z in cases.items():
        x=z.to(torch.bfloat16)
        if key=="ties": x[:,1:9:2]=-0.
        control=execute(x,-1,True)
        fresh=execute(x,8,True)
        diff=differences(fresh,control)
        assert not any(diff),(key,diff)
        assert torch.isfinite(fresh[0]).all()
        counts=fresh[3]
        assert int(counts.sum())==65536
        result[key]=dict(diff=diff,minimum=int(counts.min()),maximum=int(counts.max()))
    assert result["concentrated"]["maximum"]==8192
    assert result["balanced"]["minimum"]==result["balanced"]["maximum"]==512
    return result


def matched(d,report,stats,batches,burst):
    """Include selection, sorting, both projections and weighted merge."""
    from ffn_candidate import routed
    report["libraries"]["ffn_top8"]=built()[1]
    if "selection_edge" not in report:
        report["selection_edge"]=edge_proof()
    assert report["binaries"]["p_top8"]==report["binaries"]["p_u1"]
    assert torch.isfinite(d["logits"]).all()
    original=execute(d["logits"],-1,True)
    test=execute(d["logits"],8,True)
    assert not any(differences(original[:2],(d["weights"],d["ids"])))
    stats["selection_bits"]=differences(test,original)
    assert stats["selection_bits"]==[0]*8
    from ffn_recipe import COL_GATE,COL_DOWN
    matched_arms=("p_top8","p_issue","p_duet",*COL_GATE,*COL_DOWN)
    def call(arm):
        mass,ids,*prepared=execute(d["logits"],8 if arm in matched_arms else -1,True)
        return routed(dict(batches[arm],weights=mass),arm,ids,prepared=prepared)[-1]
    fns={a:lambda name=a:call(name) for a in ("p_u1",*matched_arms) if a in batches}
    t,outputs=paired(fns,rounds=report["rounds"],burst=burst)
    for out in outputs.values():
        assert not mismatch(out,d["out"])
    stats["from_logits"]=t
    print("router to merge",d["call"],t["median_us"],flush=True)


class Selection:
    """A Prefill-only selector for the packed-Down model in one worker.
    The token index tensor returned by fused_topk is not consumed in
    FusedTopKRouter._compute_routing. Hook the two-tensor interface there.
    """
    def __init__(self,verify):
        from vllm.model_executor.layers.fused_moe.router.fused_topk_router import FusedTopKRouter
        self.router=FusedTopKRouter
        self.control=self.router._compute_routing
        self.code=built()[1]
        self.verify=verify
        self.calls=self.checked=0
        self.pending=None

    def install(self):
        def top8(router,hidden_states,router_logits,indices_type):
            if router_logits.shape!=(8192,128):
                return self.control(router,hidden_states,router_logits,indices_type)
            assert self.pending is None and indices_type in (None,torch.int32)
            assert router.top_k==8 and router.renormalize and router.scoring_func=="softmax"
            assert hidden_states.shape==(8192,2048)
            a=execute(router_logits,8,True)
            if self.verify:
                assert torch.isfinite(router_logits).all()
                w,idx=self.control(router,hidden_states,router_logits,indices_type)
                error=differences(a,(w,idx,*bucket(idx,2)))
                assert error==[0]*8,(self.calls,error)
                self.checked+=1
            self.pending=a
            return a[:2]
        self.router._compute_routing=top8

    def take(self,weights,indices):
        assert self.pending is not None
        w,i,*prepared=self.pending
        # Prove the actual vLLM consumer refers to these results, with no
        # intervening expert remap, casting or stale dispatch packet.
        assert w.data_ptr()==weights.data_ptr() and i.data_ptr()==indices.data_ptr()
        assert i.dtype==indices.dtype and w.dtype==weights.dtype
        self.pending=None
        self.calls+=1
        return prepared

    def finish(self):
        self.router._compute_routing=self.control
        assert self.pending is None and self.calls==192
        assert self.checked==(192 if self.verify else 0)
        return dict(variant=8,calls=self.calls,checked=self.checked,sha256=self.code)
