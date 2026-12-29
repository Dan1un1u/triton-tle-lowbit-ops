"""M159. A separately named transport contract for the expert outputs.

No model hooks. Every datum is a routed BF16 projection produced by S296.
Code families quantize only the 2048-channel Down-to-merge message.
The tensor in the expert, row order, routing scores and BF16 merge rounding
remain pinned. All reports are aggregate statistics, never prompts or values.
"""
from pathlib import Path
import json

import torch


def groups(x,width,layout):
    """Partition [R,2048] inside 256-column tiles, invert by ungroup."""
    if layout=="lane":
        assert width==4 and x.size(-1)==2048
        return x.reshape(-1,128,4,4).transpose(2,3).reshape(-1,512,4)
    if width==4 and layout=="linear":
        assert x.size(-1)==2048
        return x.reshape(-1,512,4)
    assert x.size(-1)==2048 and 256%width==0 and width%16==0
    if layout=="linear": return x.reshape(-1,2048//width,width)
    if layout=="wave":
        # 16 consecutive channels, stride across independent wave columns.
        return x.view(-1,8,width//16,256//width,16).transpose(2,3).reshape(-1,2048//width,width)
    raise ValueError(layout)


def ungroup(x,layout):
    if layout=="lane":
        assert x.shape[1:]==(512,4)
        return x.reshape(-1,128,4,4).transpose(2,3).reshape(-1,2048)
    if layout=="linear": return x.reshape(-1,2048)
    if layout=="wave":
        w=x.size(-1)
        return x.reshape(-1,8,256//w,w//16,16).transpose(2,3).reshape(-1,2048)
    raise ValueError(layout)


def encode(y,width=64,layout="linear",method="peak"):
    # S296 first rounds the restored signed dot to BF16.
    assert y.dtype==torch.bfloat16
    r=groups(y,width,layout).float()
    a=r.abs().amax(2,keepdim=True)
    safe=torch.where(a>0,a,1.)
    if method=="peak":
        s=a*(1./127.)
        q=(r*(127./safe)).round().clamp(-127,127)
    elif method=="binary":
        # Exact power of two, with normal exponents in both directions.
        # M160 checks exponent codes separately from INT8 payloads.
        s=torch.exp2(torch.ceil(torch.log2(safe/127.)).clamp(-126,126))
        s=torch.where(a>0,s,1.)
        q=(r/s).round().clamp(-127,127)
    elif method=="127over":
        # Multiplying by 127 first changes rounding at exact half-codes.
        s=a*(1./127.)
        q=((r*127.)/safe).round().clamp(-127,127)
    else:
        raise ValueError(method)
    return ungroup(q.to(torch.int8),layout),s.squeeze(2).contiguous()


def unpack(q,s,layout):
    y=groups(q,2048//s.size(1),layout).float()
    return ungroup((y*s[...,None]).bfloat16(),layout)


def merge(y,inv,prob,factor):
    # M147 identifies the sum in the actual production binary.
    iv=inv.view(-1,8).long()
    p=prob.reshape(-1,8).float()
    def term(j):
        return y.index_select(0,iv[:,j]).float()*p[:,j,None]
    even=term(0)+term(2)
    odd=term(1)+term(3)
    for i in (4,6):
        even+=term(i)
        odd+=term(i+1)
    return ((even+odd)*factor).bfloat16()


def scaled_lane(x):
    """M166 independent PyTorch reference. No cast after decoding the four codes."""
    import ffn_lane_scale as spec
    assert x.dtype==torch.bfloat16 and x.is_contiguous()
    p=groups(x,4,"lane").float()
    peak=p.abs().amax(2)
    # Select the step by its exact integer significand interval. Avoid
    # log2 boundaries in the reference and any reliance on device rcp.
    word=peak.bfloat16().view(torch.int16).int()
    e=word>>7
    assert bool(((word==0)|((e>=spec.MIN_E)&(e<spec.END_E))).all())
    a=128+(word&127)
    h=torch.where(a<=158,5,torch.where(a<=190,6,torch.where(a<=222,7,torch.where(a<=254,8,10))))
    shift=((torch.where(word>0,e,127)-9)<<23).view(torch.float32)
    s=torch.where(word>0,shift*h,float(spec.step(0)))
    label=(s.view(torch.int32)>>21)-spec.BASE
    assert int(label.min())>=0 and int(label.max())<=253
    raw=p.abs()/s[...,None]
    q=torch.floor(raw+.5)*torch.sign(p)
    assert float(q.abs().amax())<=127
    data=ungroup(q*s[...,None],"lane").contiguous()
    return (q.to(torch.int8).reshape(-1,2048),label.to(torch.uint8)),data


def distance(y,x):
    assert y.shape==x.shape
    diff=(y.float()-x.float()).square().sum(1)
    energy=x.float().square().sum(1)
    zero=energy==0
    zbad=int((zero & (diff>0)).sum())
    den=energy.double().sum()
    if float(den)==0.: raise ValueError("all-zero reference")
    ratios=(diff/torch.where(zero,1.,energy)).sqrt()[~zero]
    assert bool(torch.isfinite(ratios).all())
    vals=ratios.sort().values
    return dict(l2=float((diff.double().sum()/den).sqrt()),rows=len(energy),zero_bad=zbad,
                p50=float(vals[(len(vals)-1)//2]),p99=float(vals[(99*len(vals)-1)//100]),
                max=float(vals[-1]),above_1pct=int((ratios>=.01).sum())+zbad)


def stats(d,y,truth):
    out=merge(y,d["inverse"],d["weights"],d["factor"])
    z=dict(down=distance(y,d["down"]),mix=distance(out,truth))
    if d["call"]%48!=47:
        skip=d["skip"].float()
        z["residual"]=distance((out.float()+skip).bfloat16(),(truth.float()+skip).bfloat16())
    return z


def evaluate(d):
    y=d["down"]
    n=int(d["call"])
    truth=merge(y,d["inverse"],d["weights"],d["factor"])
    # Fail closed if the input contract has drifted.
    assert truth.shape==d["out"].shape
    mask=truth.view(torch.int16)!=d["out"].view(torch.int16)
    assert not bool(mask.any()),(n,int(mask.sum()))
    x={"site":n,"verified_merge":truth.numel(),"formats":{}}
    rank=d["order"].long()%8
    for layout,width in (("linear",16),("linear",32),("linear",64),("wave",64),
                         ("linear",128),("linear",256)):
        assert torch.equal(ungroup(groups(y,width,layout),layout),y)
        for method in ("peak","binary"):
            q,s=encode(y,width,layout,method)
            v=unpack(q,s,layout)
            name=f"{layout}_{width}_{method}"
            b=x["formats"][name]=dict(bytes=q.numel()+s.numel()*4,**stats(d,v,truth))
            if width==64 and method=="peak":
                other,_=encode(y,width,layout,"127over")
                b["rounding_changes"]=int((q!=other).sum())
                for protect in (1,2,4):
                    guarded=torch.where((rank<protect)[:,None],y,v)
                    h=stats(d,guarded,truth)
                    # Theoretical packed payload, excludes indices and repacking.
                    h["bytes_min"]=(b["bytes"]*(8-protect)+y.numel()*2*protect)//8
                    x["formats"][f"{name}_first{protect}"]=h
    return x


def study(paths,report,args,load):
    rec={k:report[k] for k in ("study","ref","bus","index")}
    rec.update(diagnostic=True,verified=False,scope="algorithm deviation only, actual BF16 Down as oracle",tests=[])
    for path in paths:
        row=evaluate(load(path))
        rec["tests"].append(row)
        print("M159",row["site"],{name:round(v["mix"]["l2"]*100,4) for name,v in row["formats"].items()},flush=True)
    assert [z["site"] for z in rec["tests"]]==[0,60,120,191]
    rec["verified"]=True
    Path("ffn-return-screen.json").write_text(json.dumps(rec,allow_nan=False)+"\n")
