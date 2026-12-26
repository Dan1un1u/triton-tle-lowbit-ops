"""A/B for P dynamic range, centering, row cohorts and protected segments.

This is an offline diagnostic, not an inference path. Per-bank oracle masks
use the reference on purpose, to bound the value of a subsequent predictor.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

import torch
from algorithm import weights


def l2(x):
    return float(x.double().square().sum())


def study(layer, panels, same_head):
    f = torch.load(f"/input/tail-layer-{layer}.pt", map_location="cpu",weights_only=True)
    base = torch.load(f"/states/state-{layer}.pt",map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(f[s] for s in ("q","k","v","qs","ks"))
    order = torch.arange(262144).view(4,8,16,8,64).permute(2,0,3,1,4).reshape(-1)
    order = order if same_head else order[torch.argsort(base["inverse"].flatten().long())]
    sorted_rows=order.view(-1,64)
    result=defaultdict(list)
    for h in range(4):
        y=v[h].float()
        t=y[256:8192]
        c=t.mean(0)
        prefix_step=t.abs().amax(0).clamp_min(1.e-6)/127
        def recode(step,center):
            return ((y-center)/step).round().clamp(-127,127)*step+center
        full_step=(y-c).abs().amax(0).clamp_min(1.e-6)/127
        values={
            "prefix":recode(prefix_step,c),
            "full":recode(full_step,c),
            "prefix140":recode(prefix_step*1.4,c),
            "prefix200":recode(prefix_step*2,c),
            "scalar":recode(t.abs().max()/127,c),
            "f32":y,
        }
        for b in range(panels):
            j=((13*b+3*h)%16*32+h*8+(5*b+2*h)%8)*8+(b+3*h)%8
            r=sorted_rows[j]
            pos=r%8192+24576
            assert pos.max()//64==pos.min()//64 and (r//65536==h).all()
            end=int(pos.min())//512*512
            ck=qs.flatten()[r,None]*160000.
            prod=(q.view(-1,128)[r].float()@k[h].float().T/160000.).half()
            score=prod.float()*ck.half().float()*ks[h].half().float()
            live=torch.arange(32768)[None,:]<=pos[:,None]
            x=score.masked_fill(~live,-torch.inf).softmax(-1)
            target=x@y
            amplitude=l2(target)
            def emit(name, ans, portion=1.):
                result[name].append([l2(target-ans),amplitude,float(portion)])
            for tail in [0,1,4,8,16]:
                hi=((end//640)-tail)*640
                core=x[:,640:hi].contiguous()
                n=core.size(1)//640
                current=y[640:hi]
                fixed=target-core@current
                total=core.sum(1,keepdim=True)
                seg=core.view(64,n,640)
                def test(name,w,value="full",offset=c,den="f"):
                    val=values[value][640:hi]
                    est=w@(val-offset)
                    mass=w.sum(1,keepdim=True)
                    if den=="c":
                        ans=(fixed + est + mass*offset)/(1.+mass-total).clamp_min(1.e-20)
                    elif den=="s":
                        ans=fixed + est*(total/mass.clamp_min(1.e-20))+total*offset
                    else:
                        ans=fixed+est+total*offset
                    emit(f"{tail}.{name}",ans,core.size(1)/end)
                mx=seg.amax(2,keepdim=True).clamp_min(1.e-30)
                p127=weights(core,640,1,127,False,None)
                for value in values:
                    test("v_only."+value,core,value)
                    test("r1."+value,p127,value)
                for grouping in (1,4,64):
                    for rate in (1.,2.,4.):
                        upper=mx.view(64//grouping,grouping,n,1).amax(1,keepdim=True)
                        step=upper/(rate*127.)
                        w=((seg.view(64//grouping,grouping,n,640)/step).round().clamp(0,127)*step).view_as(core)
                        for d in ("c","f","s"):
                            test(f"cohort{grouping}.{rate}.{d}",w,den=d)
                for group in (128,320,640,1280,2560,5120,65536):
                    w=weights(core,group,1,127,False,None)
                    test(f"p{group}.f",w)
                    test(f"p{group}.c",w,den="c")
                # Oracle ablation: protect tiles with unusually large mass or
                # a large per-row dynamic range across the actual bank.
                shared = weights(core,640,64,127,False,None)
                for tag,importance in (("spread",(mx.amax(0)/mx.mean(0).clamp_min(1.e-30)).flatten()),
                                       ("mass",mx.amax(0).flatten()),
                                       ("weight",seg.sum((0,2)))):
                    order_idx=importance.argsort()
                    for frac in (.25,.5,.75):
                        take=order_idx[:round(n*frac)]
                        mask=torch.zeros(n,dtype=torch.bool)
                        mask[take]=True
                        rows=mask.repeat_interleave(640)
                        u=core[:,rows]
                        w=shared[:,rows]
                        vpart=values["full"][640:hi][rows]
                        correction=u@(current[rows]-c)
                        est=w@(vpart-c)
                        emit(f"{tail}.protect.{tag}.{frac}",target+est-correction,rows.sum()/end)
            print("FRONTIER_BANK",layer,same_head,h,b)
    summary={}
    for key,rows in result.items():
        residual,norm,ratios=zip(*rows)
        full=math.sqrt(sum(residual)/sum(norm))
        cum=0.
        pick=0.
        for re,amp,fraction in sorted(rows):
            if cum+re <= sum(norm)*.0001:
                pick+=fraction
                cum+=re
        summary[key]=dict(l2=full,share=sum(ratios)/len(rows),oracle=pick/len(rows))
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--banks",type=int,default=8)
    a=p.parse_args()
    torch.set_num_threads(5)
    result={}
    for name in ("current","same_head"):
        for layer in (144,191):
            result[f"{layer}.{name}"]=study(layer,a.banks,name=="same_head")
            Path("frontier.json").write_text(json.dumps(result))
