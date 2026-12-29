"""M15. Overlap whole-row encoding with independent matrix work. No partial scales."""
from pathlib import Path
import json
import torch
import triton
import triton.language as tl
from portable.swiglu import _swiglu_round_codes
import ffn_ops as ops
from bench_five import paired
from moe_next import binary_id
from ffn_isa import inspect


@triton.jit
def _encode_tiles(Y,Codes,Scale,Ends,First,Owner):
    tile=tl.program_id(0)//8
    e=tl.load(Owner+tile)
    if e<128:
        start=tl.load(Ends+e-1,e>0,0)
        stop=tl.load(Ends+e)
        offset=tl.load(First+e-1,e>0,0)
        row=start+128*(tile-offset)+tl.program_id(0)%8*16+tl.arange(0,16)
        col=tl.arange(0,1024)
        valid=(row[:,None]<stop)&(col[None,:]<768)
        ix=row[:,None]*768+col[None,:]
        v=tl.load(Y+ix,valid,0.).to(tl.float32)
        scale=tl.max(tl.abs(v),axis=1)*(1.0/127.0)
        safe=tl.where(scale>0.,scale,1.)
        inv=1./safe
        est=v*inv[:,None]
        z=tl.fma(tl.fma(-est,safe[:,None],v),inv[:,None],est)
        tl.store(Codes+ix,_swiglu_round_codes(z),valid)
        tl.store(Scale+row,scale,row<stop)


def sections(d,block,side=None,split_down=True,store=None):
    # 8192 tokens use distinct experts within TopK, so expert 0 cannot
    # straddle the first split. Subsequent first-tile coordinates may be
    # negative. Bounds stay in original expert-row space throughout.
    assert block>=64 and block%4==0
    ends,tiles,owner=ops.maps(d["counts"])
    data=[]
    for base in range(0,ops.TILES,block):
        n=min(block,ops.TILES-base)
        data.append((n,(ends,tiles-base if base else tiles,owner[base:])))
    h=torch.empty_like(d["mid"],dtype=torch.bfloat16)
    c=torch.empty_like(d["mid"])
    s=torch.empty_like(d["scale"])
    if split_down: y=torch.empty_like(d["down"])
    ready=[]
    parent=torch.cuda.current_stream()
    def encode(n,meta):
        k=_encode_tiles[(n*8,)](h,c,s,*meta,num_warps=4,num_stages=1,enable_fp_fusion=False)
        if store is not None: assert store.setdefault("encode",k) is k
    for n,meta in data:
        k=ops.gate_panel._square_panels[(n*12,)](
          d["x"],d["w"],d["xs"],d["ws"],*meta,d["order"],h,
          ops.TILES,0,True,16,64,1,True,1,num_warps=4,num_stages=2,enable_fp_fusion=False)
        if store is not None: assert store.setdefault("gate",k) is k
        if side is None:
            encode(n,meta)
        else:
            side.wait_stream(parent)
            with torch.cuda.stream(side):
                encode(n,meta)
                if split_down: ready.append(side.record_event())
    # After all gates are queued the last encode may still overlap Down 0.
    # An explicit record is needed per range to make that safe.
    if side is not None and not split_down: parent.wait_stream(side)
    if split_down:
        for i,(n,meta) in enumerate(data):
            if side is not None: parent.wait_event(ready[i])
            k=ops.expert._down_projection[(n*16,)](c,d["dw"],s,d["dws"],*meta,y,128,128,128,None,
                    ops.TILES,1,num_warps=8,num_stages=2,enable_fp_fusion=False)
            if store is not None: assert store.setdefault("down",k) is k
    else:
        y=ops.down(c,s,d["dw"],d["dws"],(ends,tiles,owner),store)
    z=ops.merge(y,d["weights"],d["inverse"],d["factor"],store)
    return c,s,y,z


def trial(paths,report,args,load,oracle,check):
    side=torch.cuda.Stream()
    for path in paths:
        d=load(path)
        assert int(d["counts"].max())<=8192
        def control(store=None):
            meta=ops.maps(d["counts"])
            h=ops.gate(d,meta,store)
            c,s=ops.encode(h,store)
            y=ops.down(c,s,d["dw"],d["dws"],meta,store)
            return c,s,y,ops.merge(y,d["weights"],d["inverse"],d["factor"],store)
        fns=dict(shared=control,masked=lambda store=None:sections(d,640,None,False,store))
        for block in (288,144):
            for k,v in (("serial",None),("stream",side)):
                fns[k+str(block)]=lambda store=None,b=block,q=v:sections(d,b,q,False,store)
        for k,v in (("dual",None),("dual_stream",side)):
            fns[k]=lambda store=None,q=v:sections(d,288,q,True,store)
        ref=oracle(d)
        scores={}
        for label,fun in fns.items():
            store={}
            out=fun(store)
            values={k:binary_id(h) for k,h in store.items()}
            for key in ("gate","down","mix"):
                assert values[key]==report["reference"][key]
            for key,h in store.items():
                if values[key]["sha256"] not in report["isa"]:
                    report["isa"][values[key]["sha256"]]=inspect(h)
            scores[label]=check(d,ref,out)
            assert scores[label]["ok"] and scores[label]["exact"]
            del out
        del ref
        times,res=paired(fns,rounds=report["rounds"],burst=args.burst)
        for _,(c,s,y,z) in res.items():
            assert all(torch.equal(v,d[k]) for v,k in zip((c,s,y,z),("mid","scale","down","out")))
        del res
        report["tests"].append(dict(site=d["call"],checks=scores,timing=times))
        print("stagger",d["call"],times["median_us"],flush=True)
        Path("ffn-stagger.json").write_text(json.dumps(report,allow_nan=False))
    report["verified"]=True
    Path("ffn-stagger.json").write_text(json.dumps(report,allow_nan=False))
