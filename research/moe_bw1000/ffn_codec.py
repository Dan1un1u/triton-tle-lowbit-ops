"""M36. CPU-only numerical screen of a changed Down → top-8 boundary. No runtime claims."""
import argparse
from pathlib import Path
import json
import torch


def step8(maximum,style):
    # Choose a shared positive scale. No statistics or per-layer calibration.
    if style=="power":
        peak=torch.clamp_min(maximum,2.**-80)
        return ((peak.view(torch.int32)&0x7f800000)-(6<<23)).view(torch.float32)
    s=torch.clamp_min(maximum*(1./127),2.**-80)
    if style=="bf16":
        return s.bfloat16().float()
    if style=="e6m2":
        unit=1<<21
        s=torch.clamp(s,min=2.**-32,max=1.75*2.**31)
        return ((s.view(torch.int32)+unit-1)&-unit).view(torch.float32)
    if style=="exact":
        return s
    raise ValueError(style)


def encode(value,width,style):
    x=value.reshape(-1,width)
    peak=x.abs().amax(dim=-1,keepdim=True)
    s=step8(peak,style)
    q=(x/s).round().clamp_(-127,127)
    return (q*s).reshape_as(value)


def mix(x,prob,factor,mode):
    z=x*prob
    a,b,c,d,e,f,g,h=z.unbind(1)
    if mode==0:
        total=((a+e)+(c+g))+((b+f)+(d+h))
    elif mode==1:
        total=((a+c)+(e+g))+((b+d)+(f+h))
    elif mode==2:
        # The executed S296 ISA issues three dependent packed additions on
        # each half. A bpermute combines the even and odd linear sums.
        total=(((a+c)+e)+g)+(((b+d)+f)+h)
    else:
        raise ValueError(mode)
    return (total*factor).bfloat16().float()


def reduced(x,y):
    den=x.flatten(1).square().sum(1,dtype=torch.float64)
    num=(x-y).flatten(1).square().sum(1,dtype=torch.float64)
    return torch.stack([num,den],1)


def analyze(data,count):
    inverse=data["inverse"].reshape(8192,8).long()
    assert torch.equal(torch.sort(inverse.flatten()).values,torch.arange(65536))
    sel=torch.arange(0,8192,8192//count)
    assert sel.numel()==count
    plan=[(w,mode) for w in (4,8,16,32) for mode in ("power","e6m2","bf16")]
    observations={}
    total=torch.zeros(3,dtype=torch.int64)
    for idx in sel.split(128):
        x=data["down"][inverse[idx]].float()
        pr=data["weights"].view(8192,8)[idx,:,None].float()
        assert x.shape==(len(idx),8,2048) and torch.isfinite(x).all()
        observed=data["out"][idx].float()
        terms=[mix(x,pr,data["factor"],n) for n in range(3)]
        changes=torch.tensor([int((test!=observed).sum()) for test in terms])
        total+=changes
        chosen=2
        control=terms[chosen]
        mix_ref=None
        if "skip" in data:
            skip=data["skip"][idx].float()
            mix_ref=control+skip
        for w,style in plan:
            key=style+"_"+str(w)
            y=encode(x,w,style)
            out=mix(y,pr,data["factor"],chosen)
            stats=observations.setdefault(key,dict(width=w,style=style,
                                   pair_MiB=2*(128+(256 if style=="bf16" else 128)/w),diff={}))
            for phase,ref,got in (("down",x,y),("merge",control,out),
                                  ("add",mix_ref,out+skip if mix_ref is not None else None)):
                if ref is not None:
                    stats["diff"].setdefault(phase,[]).append(reduced(ref,got))
    for val in observations.values():
        for k,parts in val["diff"].items():
            a,b=torch.cat(parts).unbind(1)
            rel=(a/b.clamp_min(1.e-40)).sqrt()
            val["diff"][k]=dict(l2=float((a.sum()/b.sum()).sqrt()),p99=float(rel.quantile(.99)),
                                worst=float(rel.max()),over_percent=int((rel>.01).sum()))
    assert int(total[2])==0,"Unexpected S296 accumulation order"
    return dict(site=data["call"],n=count,tree_diff=total.tolist(),tree=2,variants=observations)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cases",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--tokens",type=int,choices=[256,512,1024,2048,4096,8192],default=1024)
    p.add_argument("--threads",type=int,default=2)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    index=json.loads((args.cases/"index.json").read_bytes())
    assert index["profile"]=="s296"
    result=dict(reference=index["reference"],label="algorithm screen, post-Down only",tests=[])
    for file in sorted(args.cases.glob("block*-layer*.pt")):
        one=analyze(torch.load(file,map_location="cpu",weights_only=True),args.tokens)
        print(one["site"],one["tree_diff"],flush=True)
        result["tests"].append(one)
    assert len(result["tests"])==4
    with args.dest.open("x") as fp: json.dump(result,fp,allow_nan=False)
