"""Paired numerical controls on identical live INT8 activations. No speed claims."""
import argparse
import json
from pathlib import Path

import torch

from live_reference import digest, unpack


def direction(mixed,physical,target):
    """Use a common per-head reference norm to identify constructive errors."""
    base=physical.float()
    score=mixed.float()-base
    pv=target.float()-mixed.float()
    axes=(0,2)
    norm=base.square().sum(axes).clamp_min(1.e-30)
    a=score.square().sum(axes)/norm
    b=pv.square().sum(axes)/norm
    dot=(score*pv).sum(axes)/norm
    err=(target.float()-base).square().sum(axes)/norm
    assert torch.allclose(a+b+2*dot,err,atol=1.e-10,rtol=1.e-4)
    result=dict(score=a.sqrt(),pv=b.sqrt(),cross=2*dot,total=err.sqrt())
    assert all(len(t)==32 and torch.isfinite(t).all() for t in result.values())
    return {k:t.cpu().tolist() for k,t in result.items()}


@torch.no_grad()
def run(args, path):
    from pv_ref import reference, per_head
    from operator_base import distance
    import pv_stage as s

    src = path/"live.json"
    data = json.loads(src.read_bytes())
    assert data["diagnostic"] and set(args.layers)<=set(data["layers"])
    assert set(args.keys)<=set(data["keys"])
    records = {(t["layer"],t["keys"]):t for t in data["records"]}
    items = []
    for layer in args.layers:
        seen = {k:[] for k in ("k","ks","v","vs")}
        for n in data["keys"]:
            row = records[layer,n]
            f = path / f"live-{layer}-{n}.pt"
            assert f.stat().st_size == row["bytes"]
            z = {k:x.cuda() for k,x in torch.load(f,weights_only=True,map_location="cpu").items()}
            for k in seen:
                x=z[k]
                seen[k].append(unpack(x,k=="k") if len(k)==1 else x)
            if n not in args.keys:
                continue
            qkv = [(z["query"],z["scale"])] + [(torch.cat(seen[k]),torch.cat(seen[k+"s"])) for k in ("k","v")]
            for variant in args.variants:
                lead = s.FRONT[variant] if n==8192 else 0
                windows = [lead]+args.extra if lead and variant==1153 else [lead]
                for w, gain in ((w,g) for w in windows for g in args.gains):
                    cuts=[]
                    usage=[]
                    projection=None
                    if args.sharing:
                        from shared_ranges import Sharing
                        assert variant == 1246 and n == 32768 and not args.decompose
                        projection=Sharing(z["output"])
                    if args.decompose:
                        from head_causes import Projection
                        projection=Projection(z["output"])
                    _,_,physical,mixed,y,peak=reference(
                        (z["output"],None,None),128,256,s.edge_width(variant),s.k_correction(variant),
                        s.exp_mode(variant),s.p_levels(variant),s.centered_fit(variant),s.refit(variant),
                        s.fp_control(variant),s.shift_limits(variant,n),cuts,s.aligned_v(variant),w,
                        s.range_factor(variant,n),None,variant=variant,encoded=qkv,projection=projection,
                        recent_gain=gain,gain_trigger=args.gain_trigger,gain_usage=usage)
                    a = dict(layer=layer,keys=n,variant=variant,lead=w,marks=cuts,gain=gain,
                             pv_only_l2=distance(y,mixed),head_pv_l2=per_head(y,mixed),
                             algorithm_l2=distance(y,physical),peak_log2=peak)
                    if args.direction:
                        a["direction"]=direction(mixed,physical,y)
                    if usage:
                        a.update(gain_stats=usage)
                    print(layer,n,variant,w,gain,round(100*a["pv_only_l2"],5),round(max(a["head_pv_l2"])*100,5),flush=True)
                    if projection is not None:
                        a["causes"]=projection.finish(mixed,y)
                    items.append(a)
                    del physical,mixed,y
            if n==max(args.keys):
                break
    report=dict(complete=True,numerical_only=True,snapshot=digest(src),query_set=vars(args),tests=items)
    Path("control.json").write_text(json.dumps(report,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sharing",action="store_true",help="Probe consecutive 128-key P ranges on real rows")
    p.add_argument("--decompose",action="store_true")
    p.add_argument("--direction",action="store_true",help="Keep per-head score, PV and cross terms under one norm")
    p.add_argument("--layers",type=int,nargs="+",required=True)
    p.add_argument("--keys",type=int,nargs="+",required=True)
    p.add_argument("--variants",type=int,nargs="+",default=[1153,1184,1175])
    p.add_argument("--gains",type=float,nargs="+",default=[1.],
                   help="Numerical-only V gain for tokens following the calibration interval")
    p.add_argument("--gain-trigger",type=int,default=0,
                   help="Selective gain on complete 128-key groups. Threshold per 32 keys.")
    p.add_argument("--extra",type=int,nargs="+",default=[])
    torch.backends.cuda.matmul.allow_tf32=False
    run(p.parse_args(),Path("/cases"))
