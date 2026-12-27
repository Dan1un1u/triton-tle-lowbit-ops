"""Graph replay of K640 variants with the same INT8 intervals and changed peak exposure."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import pv_features as cfg
from probe_history import setup, full, measure, cal, SYMBOL, NATIVE, STEM, SdnnKernel, _mixed_launch
from compact_live import _select_repairs_vectorized, REPAIR_COPY_BLOCK
from pv_repair import grouped
from pv_targeted import choose


def measure_layer(idx,directory,kernels,*,windows=None,safe_capture=False,check_production=False,inspect_raw=None):
    assert not check_production or safe_capture
    path=directory/f"tail-layer-{idx}.pt"
    src=torch.load(path,weights_only=True,map_location="cpu")
    ctx=8192*(1+idx//48)
    assert ctx in (24576,32768)
    q,k,v,qs,ks=(src[t].cuda() for t in ("q","k","v","qs","ks"))
    assert k.size(1)==ctx and q.dtype==k.dtype==torch.int8
    layer=idx%48
    cal.HEAD_ROWS=cfg.direct_heads(layer)
    out=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    state={}
    previous=full._native_kernel
    def patch(name,device):
        if name!=NATIVE:
            return previous(name,device)
        def call(*args,clusters,cores):
            assert args[12]==0
            state["scratch"]=[args[i]for i in (6,7,9)]
            label=state["arm"]
            if label=="zero":
                args=(*args[:-1],state["fp"])
            elif label=="127" and "fp" not in state:
                disabled=args[-1].clone()
                disabled[8:].zero_()
                state["fp"]=disabled
                if windows is not None:
                    assert cfg.POLICY==29 and not cfg.COUNT and tuple(args[-1].shape)==(12,)
                    assert tuple(args[-1][8:].cpu().tolist())==tuple(cfg.layer_budget(layer))
                    state["tables"]={}
                    for name, table in windows.items():
                        assert name not in ("zero","127") and len(table)==4
                        control=disabled.clone()
                        control[8:].copy_(torch.tensor(table,dtype=control.dtype,device=control.device))
                        state["tables"][name]=control
            elif windows is not None and label in windows:
                args=(*args[:-1],state["tables"][label])
            kernels["127" if label=="zero" else label](*args,clusters=clusters,cores=cores)
        return _mixed_launch(call,device,ctx,224)
    full._native_kernel=patch
    try:
        compute=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL,layer=layer,
            certified_v_gain=True,refine_peak=cfg.recent_layer(layer,ctx))
    finally:
        full._native_kernel=previous
    ready,mac,guard,_,norm=compute.stages
    args=ready(prepare=True)
    def invoke(t):
        state["arm"]=t
        mac(args)
    invoke("127")
    scratch=state["scratch"]
    def copy(tag):
        for x in scratch:
            x.view(torch.int32).fill_(0x7fc15221)
        flags.fill_(-1)
        out.view(torch.int16).fill_(0x7f85)
        invoke(tag)
        guard(args)
        norm(args)
        vals=[x.cpu().view(torch.int32) for x in (*scratch,flags,out)]
        assert all(not (x==0x7fc15221).any() for x in vals[:3])
        assert not (vals[-1].view(torch.int16)==0x7f85).any()
        plan=_select_repairs_vectorized(flags.cpu())
        alt=None
        if plan:
            # The SF29 source tensor was finalized with bucketed, non-fused
            # reduction. Changing its repair rounding is a second treatment.
            # Compare the production repair separately on the exact same
            # K640 result. Timed graphs below include neither repair.
            if safe_capture and (tag=="127" or check_production):
                alt=out.clone()
                fix=choose(compute,q,k,v,qs,ks,plan,alt,inverse=args[3]) if cfg.TARGETED else None
                (fix or grouped(q,k,v,qs,ks,plan,alt,REPAIR_COPY_BLOCK,bucketed=True))()
            if safe_capture:
                grouped(q,k,v,qs,ks,plan,out,REPAIR_COPY_BLOCK,bucketed=True,reduce_cols=0)()
            else:
                fix=choose(compute,q,k,v,qs,ks,plan,out,inverse=args[3]) if cfg.TARGETED else None
                (fix or grouped(q,k,v,qs,ks,plan,out,REPAIR_COPY_BLOCK,bucketed=True))()
        data=out.cpu()
        assert torch.isfinite(data).all()
        info=dict(marks=[sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                          for x in (*vals,data)],tiles=sum(len(t) for _,t in plan),
                  invalid=[int((~torch.isfinite(t.view(torch.float32))).sum()) for t in vals[:3]],
                  zeros=int((vals[1].view(torch.float32)<=0).sum()))
        if safe_capture and tag=="127":
            z=data if alt is None else alt.cpu()
            assert torch.isfinite(z).all()
            info["alternate_repair"]=dict(changed=int((data!=z).sum()),
                sse=float((z.float()-data.float()).square().sum(dtype=torch.double)) if alt is not None else 0.)
        if inspect_raw is not None:
            info["consumer_receipt"]=inspect_raw(vals[:3])
        if check_production:
            deployed=data if alt is None else alt.cpu()
            assert torch.isfinite(deployed).all()
            info["production_digest"]=sha256(deployed.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            if tag=="zero":
                state["prod_ref"]=deployed.float()
                info["production_energy"]=float(state["prod_ref"].square().sum(dtype=torch.double))
            else:
                residual=deployed.float()-state["prod_ref"]
                info["production_error"]=float(residual.square().sum(dtype=torch.double))
        return data,info
    def audit():
        ref,ref_info=copy("zero")
        s=ref.float()
        power=s.square().sum(dtype=torch.double).item()
        assert power>0.
        row={}
        for tag in kernels:
            data,info=copy(tag)
            if tag=="127":
                assert torch.equal(data,src["output"]),(idx,info["tiles"],int((data!=src["output"]).sum()))
                info["vs_capture"]=int((data!=src["output"]).sum())
            delta=(data.float()-s).square().sum(dtype=torch.double).item()
            if (not windows or tag=='127') and not sum(n for _,n in cfg.intervals(layer,ctx)):
                assert delta==0.
            row[tag]=dict(error=delta,**info)
        return dict(arms=row,power=power,zero=ref_info)
    first=audit()
    order=["zero",*kernels]
    start=idx%len(order)
    timed=measure({tag:lambda name=tag:invoke(name)for tag in order[start:]+order[:start]})
    second=audit()
    assert first==second,idx
    print("SAT",idx,first["arms"]["127"]["vs_capture"],*[round((t["error"]/first["power"])**.5*100,4)
          for t in first["arms"].values()],flush=True)
    return dict(source=sha256(path.read_bytes()).hexdigest(),before_after=True,timing=timed,**first)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states",type=Path,default=Path("/states"))
    p.add_argument("--indices",nargs="+",type=int,default=list(range(96,192)))
    p.add_argument("--modes",nargs="+",default=["127","160","192","254"])
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    assert not opt.out.exists() and opt.modes[0]=="127" and len(set(opt.modes))==len(opt.modes)
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    ops={n:SdnnKernel(STEM,Path("arms",n+".xpubin"))for n in opt.modes}
    hashes={n:sha256(op.blob).hexdigest() for n,op in ops.items()}
    assert len(set(hashes.values()))==len({op.function.value for op in ops.values()})==len(ops)
    assert hashes["127"].startswith("d7022af7")
    report=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
               symbols=hashes,source=STEM,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in opt.indices:
            report["rows"][idx]=measure_layer(idx,opt.states,ops)
            opt.out.write_text(json.dumps(report,allow_nan=False))
