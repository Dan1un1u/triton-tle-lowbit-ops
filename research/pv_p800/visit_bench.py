"""Stress a second INT8 PV span by rotating only the producer addresses.

No full-model claim. The common launch gets the original unpermuted K and
V, all actual scales and a four-word table. The comparison preorders K/V
and K scale ahead of time to provide a zero-address-cost control and a
bit-exact reference for all accumulators. Reference reordering time is
intentionally excluded. Never modify the physical cache.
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
from visit_geometry import Visit


def permutation(base,visits,n):
    assert base.size(0)==4 and base.is_contiguous() and base.size(1)>=(n+1)*640
    host=base.cpu().clone()
    for h,visit in enumerate(visits):
        ix=visit.order(n)
        assert sorted(ix)==list(range(n))
        work=host[h,640:(n+1)*640].view(n,-1)
        work.copy_(work.index_select(0,torch.tensor(ix)))
    return host.to(base.device)


def test(idx,path,kernel,visits,include_control=False):
    ctx=24576 if idx<144 else 32768
    layer=idx%48
    f=torch.load(path,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(f[t].cuda() for t in ("q","k","v","qs","ks"))
    assert k.size(1)==ctx and q.dtype==k.dtype==torch.int8
    cal.HEAD_ROWS=cfg.direct_heads(layer)
    out=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    previous=full._native_kernel
    state={"arm":"observe"}
    arms={"float":"pinned","linear":"pinned","visit_plain":"visit","preordered":"pinned","visit":"visit"}
    if include_control:
        arms["deployed"]="pinned"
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
            if key=="preordered":
                for slot,ordered in state["ordered"].items():
                    inputs[slot]=ordered
            kernel[arms[key]](*inputs,clusters=clusters,cores=cores)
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
    n=(ctx-8192)//640-1
    state["ordered"]={i:permutation(args[i],visits,n) for i in (1,2,4)}
    control={}
    for tag in arms:
        a=args[-1].cpu().clone()
        if tag=="deployed":
            assert tuple(a[8:].tolist())==tuple(cfg.layer_budget(layer))
            control[tag]=args[-1]
            continue
        words=[t.instruction(ctx,tag=="visit") if tag!="float" else 0 for t in visits]
        a[8:]=torch.tensor(words,dtype=a.dtype)
        assert a[8:].tolist()==words
        control[tag]=a.cuda()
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
        records=[t.cpu().contiguous().view(torch.int32) for t in (*tmp,flags,out)]
        assert all(not (x==magic).any()for x in records[:3])
        assert not (records[-1].view(torch.int16)==0x7f85).any()
        return records
    def compare():
        for control,probe in (("linear","visit_plain"),("preordered","visit")):
            a=capture(control)
            b=capture(probe)
            for j,(x,y) in enumerate(zip(a,b)):
                assert torch.equal(x,y),(idx,probe,j,int((x!=y).sum()))
    compare()
    order=list(arms)
    j=idx%len(order)
    ts=measure({t:lambda s=t:launch(s)for t in order[j:]+order[:j]})
    compare()
    repairs=sum(len(t) for _,t in _select_repairs_vectorized(flags.cpu()))
    print("VISIT",idx,repairs,*[round(ts[x]["ms"],4)for x in arms],flush=True)
    return dict(exact_before_after=True,deployed=cfg.intervals(layer,ctx) if include_control else None,visits=[list(vars(x).values())for x in visits],timing=ts,repair_flags=repairs)


def main():
    a=ArgumentParser()
    a.add_argument("--input",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    a.add_argument("--indices",type=int,nargs="+",default=list(range(96,192)))
    a.add_argument("--selection",type=Path,help="Use measured feasible indices instead of eight-panel test")
    a.add_argument("--compare-control",action="store_true")
    args=a.parse_args()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    kernels={n:SdnnKernel(STEM,Path("arms",n+".xpubin"))for n in ("pinned","visit")}
    codes={n:sha256(op.blob).hexdigest() for n,op in kernels.items()}
    assert len(set(codes.values()))==len({x.function.value for x in kernels.values()})==2
    assert not args.out.exists() and codes["pinned"].startswith("d7022af7")
    selection=None if args.selection is None else json.loads(args.selection.read_bytes())["methods"]["two"]["selection"]
    data=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],binaries=codes,
              actual_selection=selection is not None,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices:
            if selection is not None:
                visits=[Visit(*v)for v in selection[i-96]["indices"]]
            else:
                # Fixed budget. Different gaps, starts and number of panels
                # in the second interval, with a protected initial history.
                visits=[Visit(0,4,12,16),Visit(1,3,18,24),Visit(0,7,10,11),Visit(2,5,9,14)]
            data["rows"][i]=test(i,args.input/f"tail-layer-{i}.pt",kernels,visits,args.compare_control)
            args.out.write_text(json.dumps(data,allow_nan=False))


if __name__=="__main__":
    main()
