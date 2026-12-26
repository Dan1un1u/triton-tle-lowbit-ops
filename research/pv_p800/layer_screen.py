"""Estimate PV distortion across the complete stack on a separate calibration request.

A sample is a full physical 64-query bank, including the original anchor sort.
Repaired query rows are excluded from comparisons of the fast paths. Their
device output is still checked in the comparison with stable Softmax.
This is sensitivity analysis, not a replacement for full PyTorch replay.
"""
import argparse
import json
import math
from pathlib import Path
from collections import defaultdict

import torch
from pv_rounding import fast_weights


def row_sse(x):
    return x.square().sum(1, dtype=torch.float64)


def assess(source, banks, coverage):
    state=torch.load(source,map_location="cpu",weights_only=True)
    if "q" not in state:
        frame=torch.load(Path("/input")/source.name.replace("state-","tail-layer-"),map_location="cpu",weights_only=True)
        frame.update(state)
        frame["output"]=frame["out"]
        frame.setdefault("repair_plan",())
        state=frame
    q,k,v,qs,ks=(state[n] for n in ("q","k","v","qs","ks"))
    assert q.dtype==k.dtype==torch.int8
    ctx=k.size(1)
    assert ctx in (24576,32768)
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    inverse=state["inverse"].flatten().long()
    sorted_rows=layout[torch.argsort(inverse)].view(-1,64)
    anchors=state["center"].view(4096,-1).float()
    assert (anchors[:,:1]==anchors).all()
    flags=torch.zeros((32,64),dtype=torch.bool)
    for window,tiles in state["repair_plan"]:
        for head,tile in tiles:
            flags[head,window//128+tile]=True
    results=[]
    columns=torch.arange(ctx)[None,:]
    for h in range(4):
        summaries=defaultdict(lambda:torch.zeros((2,8),dtype=torch.float64))
        steps=state["factors"][h].item()
        vv=v[h].half().float()
        prefix=vv[256:8192]
        vg=max(1,min(127,math.floor(112./max(float(prefix.abs().max()),1.e-5))))
        center=prefix.mean(0)
        scale=(prefix-center).abs().amax(0).clamp_min_(1.e-5)*1.4/127.
        clip=float(((prefix*vg).abs()>127).float().mean())
        snr=float((prefix-(prefix*vg).round().clamp(-128,127)/vg).norm()/prefix.norm().clamp_min(1.e-10))
        K=k[h].float().T.contiguous()
        device=state["output"].transpose(0,1).reshape(-1,128)
        head_rows=torch.zeros(8,dtype=torch.long)
        history=0
        affected=0
        for b in range(banks):
            window=(13*b+3*h)%16
            segment=(5*b+2*h+b//16)%8
            bank=(b+3*h+b//8)%8
            j=(window*32+h*8+segment)*8+bank
            index=sorted_rows[j]
            ids=index//8192-8*h
            positions=index%8192+ctx-8192
            assert (ids>=0).all() and (ids<8).all()
            boundary=int(positions.min())//512*512
            assert int(positions.max())//512*512==boundary
            mask=columns<=positions[:,None]
            repair=flags[index//8192,(index%8192)//128]
            keep=~repair
            affected+=int(repair.sum())
            history+=int((positions+1)[keep].sum())
            head_rows.index_add_(0,ids,keep.long())
            dot=q.reshape(-1,128)[index].float()@K
            row_qs=qs.reshape(-1,1)[index]
            score=(dot*row_qs*ks[h,None,:]).masked_fill_(~mask,-torch.inf)
            stable=torch.softmax(score,dim=-1)@vv
            p=fast_weights(dot,row_qs,ks[h,None,:],anchors[j,0],columns>=boundary,math.log(steps),mask)
            p[:,boundary:]*=steps
            p[repair]=0.
            num=p@vv
            den=p.sum(1,keepdim=True)
            assert (den[keep]>0).all() and torch.isfinite(num[keep]).all(),(source,h,b)
            den[repair]=1.
            base=num/den

            def record(label,trial,ref,active=keep):
                error=row_sse(trial[active]-ref[active])
                scale=row_sse(ref[active])
                summaries[label].index_add_(1,ids[active],torch.stack((error,scale)))
            output=device[index].float()
            record("device_stable",output,stable,torch.ones_like(keep))
            record("floatpv_stable",base,stable)
            record("device_floatpv",output,base)
            m=min((boundary-640)//640,max(coverage))
            high=(m+1)*640
            t=vv[640:high].view(m,640,128)
            w=p[:,640:high].view(64,m,640).transpose(0,1)
            gain=127./w.amax((1,2),keepdim=True).clamp_min_(1.e-7)
            code=(w*gain).round().clamp_(0.,127.)/gain
            mass=(code-w).sum(2,keepdim=True).cumsum(0)
            current=w@t
            rec=(t*vg).round().clamp_(-128,127)/vg
            vc=((t-center)/scale).round().clamp_(-128,127)*scale+center
            for tag,value in (("head",rec),("channel",vc),("p_only",t)):
                delta=(code@value-current).cumsum(0)
                for n in coverage:
                    if n>m:
                        continue
                    record(f"{tag}_{n}",(num+delta[n-1])/(den+mass[n-1]).clamp_min(1.e-15),base)
        errors={}
        for tag,(err,norm) in summaries.items():
            ls=(err/norm.clamp_min(1.e-20)).sqrt()
            errors[tag]=[float(err.sum()),float(norm.sum()),float(ls.max())]
        results.append(dict(kv=h,vg=vg,clip=clip,noise=snr,raw=errors,heads=head_rows.tolist(),
                            pairs=history,affected=affected))
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("live-tensors"))
    p.add_argument("--banks",type=int,default=16)
    p.add_argument("--out",type=Path,default=Path("layer-screen.json"))
    p.add_argument("--panels",type=int,nargs="+",default=[1,2,3,4,8,12,16,24])
    args=p.parse_args()
    torch.set_num_threads(4)
    result={}
    for src in sorted(list(args.root.glob("tail-layer-*.pt"))+list(args.root.glob("state-*.pt"))):
        index=int(src.stem.split("-")[-1])
        if index<96: continue
        rows=assess(src,args.banks,args.panels)
        result[index]=rows
        print(index,[r["vg"] for r in rows], [round(math.sqrt(sum(r["raw"][k][0] for r in rows)/
              max(1.e-22,sum(r["raw"][k][1] for r in rows))),5)
              for k in ("device_stable","device_floatpv","head_4","channel_4")])
        args.out.write_text(json.dumps(result,allow_nan=False))
    assert result


if __name__=="__main__":
    main()
