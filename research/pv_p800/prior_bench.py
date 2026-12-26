"""Ceiling test of causally predicted permutations on the deployed K640.

Apply the same reordering to K, K scales and the FP16 V consumer tensor
after prefix gains and peak probes. Keep raw operands unpermuted for repair.
Timing excludes all work except the K640 kernel. Unscored calibration rows
also inform the budgets, so these results cannot justify deployment.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import pv_features as cfg
from probe_history import (setup,full,measure,cal,SYMBOL,NATIVE,STEM,
                           SdnnKernel,_mixed_launch)
from compact_live import _select_repairs_vectorized
from compact_live import REPAIR_COPY_BLOCK
from pv_repair import grouped
from permutation_bench import permutations


def reordered(t,perm):
    assert t.shape[:2]==(4,32768) and t.is_contiguous(),(t.shape,t.stride())
    a=t.cpu()
    return a[torch.arange(4)[:,None],perm].contiguous().to(t.device)


def test(idx,kernel,fit):
    ctx=32768
    layer=idx-144
    path=Path(f"/states/tail-layer-{idx}.pt")
    raw=path.read_bytes()
    source=sha256(raw).hexdigest()
    del raw
    prior=path.with_name(f"tail-layer-{idx-48}.pt")
    other=torch.load(prior,map_location="cpu",weights_only=True)
    f=torch.load(path,map_location="cpu",weights_only=True)
    for t in ("k","ks","v"):
        assert torch.equal(other[t][:,:16000],f[t][:,:16000]),(idx,t)
    del other
    assert f["layer"]==layer
    q,k,v,qs,ks=(f[t].cuda() for t in ("q","k","v","qs","ks"))
    assert k.size(1)==ctx and q.dtype==k.dtype==torch.int8
    cal.HEAD_ROWS=cfg.direct_heads(layer)
    out=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    previous=full._native_kernel
    state={"arm":"observe"}
    names={"previous_mean":512,"previous_dense":64}
    arms=["float","deployed","original"]
    for name in names:
        arms.extend([name+"_fp",name])
    def patch(name,device):
        if name!=NATIVE:
            return previous(name,device)
        def actual(*args,clusters,cores):
            assert args[12]==0
            key=state["arm"]
            if key=="observe":
                state["args"]=args
                return
            inputs=list(args)
            inputs[-1]=state["control"][key]
            if key in state["ordered"]:
                for slot,ordered in state["ordered"][key].items():
                    inputs[slot]=ordered
            kernel(*inputs,clusters=clusters,cores=cores)
        return _mixed_launch(actual,device,ctx,224)
    full._native_kernel=patch
    try:
        compute=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL,layer=layer,
                certified_v_gain=True,refine_peak=cfg.recent_layer(layer,ctx))
    finally:
        full._native_kernel=previous
    ready,mac,guard,_,norm=compute.stages
    inputs=ready(prepare=True)
    mac(inputs)
    args=state["args"]
    assert args[-1].numel()==12
    state["ordered"]={}
    permutation_hash={}
    for name,stride in names.items():
        _,tab=permutations(layer,stride)
        perm=tab["move1"]
        permutation_hash[name]=sha256(perm.numpy().tobytes()).hexdigest()
        state["ordered"][name]={i:reordered(args[i],perm) for i in (1,2,4)}
        state["ordered"][name+"_fp"]=state["ordered"][name]
    counts={}
    control={}
    for name in arms:
        a=args[-1].cpu().clone()
        if name=="deployed":
            assert tuple(a[8:].tolist())==tuple(cfg.layer_budget(layer))
            control[name]=args[-1]
        else:
            h=fit[name]["all"]["per_head"][layer] if name in fit else [0]*4
            assert len(h)==4 and max(h)<=24 and min(h)>=0
            counts[name]=h
            a[8:]=torch.tensor(h,dtype=a.dtype)*4096
            control[name]=a.cuda()
    state["control"]=control
    tmp=[args[i]for i in (6,7,9)]
    def launch(tag):
        state["arm"]=tag
        mac(inputs)
    def capture(tag):
        magic=0x7fc13579
        for t in tmp:
            t.view(torch.int32).fill_(magic)
        out.view(torch.int16).fill_(0x7f85)
        flags.fill_(-1)
        launch(tag)
        guard(inputs)
        norm(inputs)
        plan=_select_repairs_vectorized(flags.cpu())
        raw=[t.cpu().contiguous()for t in tmp]
        assert all(not (t.view(torch.int32)==magic).any()for t in raw)
        assert not (out.cpu().view(torch.int16)==0x7f85).any()
        if plan:
            grouped(q,k,v,qs,ks,plan,out,REPAIR_COPY_BLOCK,bucketed=True)()
        data=out.cpu()
        assert torch.isfinite(data).all()
        stamp=[sha256(t.view(torch.uint8).numpy().tobytes()).hexdigest()for t in (*raw,flags.cpu(),data)]
        return data,dict(digests=stamp,repair_tiles=sum(len(t)for _,t in plan),
                nonfinite=[int((~torch.isfinite(t)).sum())for t in raw],
                nonpositive_mass=int((raw[1]<=0).sum()))
    def check():
        controls={}
        row={}
        for arm in arms:
            data,info=capture(arm)
            if arm=="float" or arm.endswith("_fp"):
                controls[arm]=data
            ref=controls[arm+"_fp"] if arm in names else controls["float"]
            def compare(x):
                return [float((data.float()-x.float()).square().sum()),float(x.float().square().sum())]
            info.update(versus_ordered=compare(ref),versus_float=compare(controls["float"]))
            row[arm]=info
        return row
    record=check()
    j=idx%len(arms)
    ts=measure({t:lambda s=t:launch(s)for t in arms[j:]+arms[:j]})
    second=check()
    assert record==second,(idx,[k for k in arms if record[k]!=second[k]])
    print("PRIOR",idx,*[round(ts[x]["ms"],4) for x in arms],flush=True)
    return dict(stable=True,counts=counts,source=[sha256(prior.read_bytes()).hexdigest(),source],
                deployed=cfg.intervals(layer,ctx),marks=permutation_hash,check=record,timing=ts)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--layers",type=int,nargs="+",default=list(range(144,192)))
    a=p.parse_args()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    op=SdnnKernel(STEM,Path("long_variant",STEM+".xpubin"))
    code=sha256(op.blob).hexdigest()
    assert not a.out.exists() and code.startswith("d7022af7")
    source=Path("temporal.json").read_bytes()
    fit=json.loads(source)["fit"]
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=code,fit=sha256(source).hexdigest(),rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in a.layers:
            result["rows"][i]=test(i,op,fit)
            a.out.write_text(json.dumps(result,allow_nan=False))
