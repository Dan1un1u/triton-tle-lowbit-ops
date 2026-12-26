"""Screen INT8 exposure location, clip, and physical sharing using fixed calibration input.

All comparisons are algorithmic, relative to the same QK and FP16 LUT followed by
floating PV. SSEs, never the activation tensors, leave the private machine.
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from pv_rounding import fast_weights


def study(source,banks):
    state=torch.load(source,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(state[n] for n in ("q","k","v","qs","ks"))
    q=q.reshape(-1,128).float()
    qs=qs.flatten()
    ctx=k.size(1)
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    rows=layout[torch.argsort(state["inverse"].flatten().long())].view(-1,64)
    anchors=state["center"].view(4096,-1).float()
    flags=torch.zeros((32,64),dtype=torch.bool)
    for w,tiles in state["repair_plan"]:
        for head,tile in tiles:
            flags[head,w//128+tile]=True
    records=[]
    for h in range(4):
        stats=defaultdict(lambda:[0.,0.,0.,0.])
        v0=v[h].half().float()
        vg=max(1,min(127,math.floor(112./max(1.e-5,float(v0[256:8192].abs().amax())))))
        vc=(v0*vg).round().clamp(-128,127)/vg
        k0=k[h].float()
        coeff=float(state["factors"][h])
        centers=v0[256:8192].mean(0)
        for b in range(banks):
            # Each pair calibrates on disjoint windows, segments and banks.
            w=(b*3+5*h+2)%16
            seg=(b*7+h+1+b//16)%8
            bank=(b*5+3*h+b//8+4)%8
            j=(w*32+h*8+seg)*8+bank
            rid=rows[j]
            pos=rid%8192+ctx-8192
            end=int(pos.min())//512*512
            valid=~flags[rid//8192,rid%8192//128]
            assert (rid//65536==h).all()
            key=torch.arange(ctx)[None,:]
            p=fast_weights(q[rid]@k0.T,qs[rid,None],ks[h,None,:],anchors[j,0],
                           key>=end,math.log(coeff),key<=pos[:,None])
            p[:,end:]*=coeff
            p[~valid]=0
            d=p.sum(1,keepdim=True)
            d[~valid]=1.
            assert (d>0).all()
            num=p@v0
            true=num/d
            n=end//640-1
            hi=(1+n)*640
            x=p[:,640:hi].view(64,n,640).transpose(0,1).contiguous()
            vv=vc[640:hi].view(n,640,128)
            base=x@v0[640:hi].view(n,640,128)
            peak=x.amax((1,2),keepdim=True).clamp_min(1.e-7)
            norm=float(true.square().sum(dtype=torch.float64))
            pairs=float((pos+1).sum())

            def observe(name,dn,dd,tiles):
                trial=(num+dn)/(d+dd).clamp_min(1.e-20)
                delta=trial-true
                rec=stats[name]
                rec[0]+=float(delta.square().sum(dtype=torch.float64))
                rec[1]+=norm
                rec[2]+=640*tiles*int(valid.sum())
                rec[3]+=pairs

            for mode in ("actual","constant","clip125","clip150","clip200","clip400","pow2","up","down"):
                scale=peak/127
                if mode=="constant":
                    scale=1./1024
                elif mode.startswith("clip"):
                    scale=scale/(int(mode[4:])/100)
                elif mode=="pow2":
                    scale=scale.log2().ceil().exp2()
                alpha=1.05 if mode=="up" else .95 if mode=="down" else 1.
                y=(x/scale).round().clamp_(0.,127.)*(scale*alpha)
                err=y@vv-base
                dm=(y-x).sum(-1,keepdim=True)
                if mode in ("actual","clip200","clip400"):
                    observe(mode+"_fpd",err.sum(0)-dm.sum(0)*centers,0,n)
                for count in [2,4,8,12,16,n]:
                    if n<count: continue
                    suffix="all" if count==n else str(count)
                    observe(mode+"_"+suffix,err[:count].sum(0),dm[:count].sum(0),count)
                    if count!=n and mode=="actual":
                        for label,a in [("center",(n-count)//2),("end",n-count)]:
                            observe(label+"_"+suffix,err[a:a+count].sum(0),dm[a:a+count].sum(0),count)
                        # Errors of evenly spaced panels at the same exposure.
                        idx=torch.arange(count)*n//count
                        observe("stride_"+suffix,err[idx].sum(0),dm[idx].sum(0),count)
        records.append(dict(head=h,vg=vg,stats=dict(stats)))
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--banks",type=int,default=8)
    p.add_argument("--input",type=Path,default=Path("/states/fast2/live-tensors"))
    p.add_argument("--layers",type=int,nargs="+",default=list(range(48)))
    p.add_argument("--out",type=Path,default=Path("bands.json"))
    args=p.parse_args()
    torch.set_num_threads(4)
    result={}
    for l in args.layers:
        result[l]=study(args.input/f"tail-layer-{144+l}.pt",args.banks)
        print("EXPOSURE",l,[h["vg"] for h in result[l]])
        args.out.write_text(json.dumps(result,allow_nan=False))
