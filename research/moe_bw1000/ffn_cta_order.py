"""M152. Change only the sequence of CTA pairs on the main packed panels.

The permutation is constant for the 8K geometry. Its lookup is included in
every variant including the identity. Only the unmodified kernel lacks it.
"""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from ffn_cta_table import TILES,WIDTHS,order,window_stats
from ffn_width import _body
from ffn_scaled import _post


@triton.jit
def _task(X,W,S,U,O,P,Y,Ids,GATE:tl.constexpr):
    key=tl.load(Ids+tl.program_id(0))
    j=key&7
    t=tl.load(P+(key>>3))
    n=t>>23
    if GATE:
        if n>64:
            _body(X,W,S,U,O,Y,t,j,True,128,256,64,0,8)
        elif n>32:
            _body(X,W,S,U,O,Y,t,j,True,64,256,64,0,8)
        elif n>0:
            _body(X,W,S,U,O,Y,t,j,True,32,256,64,0,8)
    else:
        if n>64:
            _post(X,W,S,U,Y,t,j,128,1)
        elif n>32:
            _post(X,W,S,U,Y,t,j,64,1)
        elif n>0:
            _post(X,W,S,U,Y,t,j,32,1)


def study(paths,r,args,load,oracle,check):
    from bench_five import paired
    from ffn_dw_live import pack_checked
    from ffn_pitch_live import prepare
    from ffn_candidate import mapped,project,restore
    from ffn_native import bucket
    from moe_next import binary_id
    import ffn_ops as ops
    arm="p_u1"
    r.update(control=arm,diagnostic=True,projection="permutation lookup",maps={},objects={})
    def plan(n):
        result={}
        for window in WIDTHS:
            a=order(n,window)
            assert len(a)==n*TILES and sorted(a)==order(n,1)
            result["w"+str(window)]=torch.tensor(a,device="cuda",dtype=torch.int32)
        return result
    gs,ds=plan(6),plan(8)
    r["maps"]={"gate_bytes":TILES*6*4,"down_bytes":TILES*8*4}
    def save():
        Path("ffn-order.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        ref=oracle(d)
        a=prepare(d,arm,{})
        a["dw"]=pack_checked(d["dw"],60)
        meta=mapped(ops.maps(a["counts"]),arm)
        packet=meta[2]
        assert packet.numel()==TILES
        sample=dict(site=d["call"],checks={},windows={})
        pp=packet.reshape(-1).cpu().tolist()
        for cols in (6,8):
            sample["windows"][cols]={w:window_stats(pp,order(cols,w)) for w in WIDTHS}
        def call(k,gate,x,w,s,u,o,p):
            table=(gs if gate else ds)[k]
            name="gate" if gate else "down"
            y=x.new_empty((65536,768 if gate else 2048),dtype=torch.bfloat16)
            kw={} if gate else dict(sched_latency="mmac5-ds10")
            h=_task[(table.numel(),)](x,w,s,u,o,p,y,table,gate,num_warps=8,num_stages=2,
                                     enable_fp_fusion=False,**kw)
            # Rebinding arguments must not trigger another permutation-specific JIT.
            if not torch.cuda.is_current_stream_capturing():
                identity=binary_id(h)
                assert r["objects"].setdefault(name,identity)==identity
            return y
        def gate(k,o=a["order"],p=packet):
            if k==arm:
                return project(dict(a,order=o),(meta[0],meta[1],p),arm)
            return call(k,True,a["x"],a["w"],a["xs"],a["ws"],o,p)
        def down(k,c=d["mid"],s=d["scale"],p=packet):
            if k==arm:
                return restore(c,s,a["dw"],a["dws"],(meta[0],meta[1],p),arm)
            return call(k,False,c,a["dw"],s,a["dws"],a["order"],p)
        def chain(g,t):
            o,_,inverse,_,_,p=bucket(d["ids"],2)
            c,s=ops.encode(gate(g,o,p))
            y=down(t,c,s,p)
            return c,s,y,ops.merge(y,d["weights"],inverse,d["factor"])
        modes={arm:(arm,arm)}
        for k in gs:
            modes["gate_"+k]=(k,arm)
            modes["down_"+k]=(arm,k)
        target=gate(arm)
        assert torch.equal(target,ops.gate(d,ops.maps(d["counts"])))
        for name,pair in modes.items():
            result=check(d,ref,chain(*pair))
            assert result["exact"] and result["ok"],result
            sample["checks"][name]=result
        for name,fn,out in (("gate",gate,target),("down",down,d["down"]),("from_topk",None,None)):
            choices={k:lambda t=k:fn(t) for k in (arm,*gs)} if fn else {
                k:lambda t=pair:chain(*t) for k,pair in modes.items()}
            timing,res=paired(choices,rounds=r["rounds"],burst=args.burst)
            for key,z in res.items():
                if fn:
                    assert torch.equal(out.view(torch.uint8),z.view(torch.uint8))
                else:
                    assert check(d,ref,z)==sample["checks"][key]
            sample[name]=timing
            print("M152",d["call"],name,timing["median_us"],flush=True)
            del res,z
        r["tests"].append(sample)
        save()
    r["verified"]=True
    save()
