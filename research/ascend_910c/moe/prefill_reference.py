"""Full-row CPU W8A8 reference. Outputs only aggregate statistics.

Run separately from time-sensitive measurements. The trace inputs include
original tokens' hidden vectors, BF16 route probabilities and the quantized
weights. No output tensor or per-token statistics leave this process.
"""
from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
import math
import torch
from reference import int_mm, factor, as_cpu


class Metrics:
    def __init__(self):
        self.acc=defaultdict(lambda:[0,0,0.,0.,0.])

    def record(self,key,a,b):
        assert a.shape==b.shape
        a=a.float()
        b=b.float()
        delta=a-b
        item=self.acc[key]
        item[0]+=a.numel()
        item[1]+=int(delta.count_nonzero())
        item[2]+=float(delta.square().sum(dtype=torch.float64))
        item[3]+=float(b.square().sum(dtype=torch.float64))
        item[4]=max(item[4],float(delta.abs().max()))

    def report(self):
        result={}
        for key,(elements,n,se,norm,peak) in self.acc.items():
            assert all(math.isfinite(v) for v in (se,norm,peak))
            result[key]=dict(elements=elements,different=n,l2=math.sqrt(se/max(1.e-60,norm)),max_abs=peak)
        return result


def act(gate,xs,gain):
    g,u=(gate.float()*(xs[:,None]*gain)).chunk(2,1)
    h=(g*u/(1.+torch.exp(-g))).half().float()
    top=h.abs().amax(1)
    code=(h*(127./top.clamp_min(2.**-24))[:,None]).round().clamp(-127,127)
    return code.to(torch.int8),top*(1./127.)


def inputs(h):
    scale=h.float().abs().amax(1)/127.
    code=(h.float()/scale.clamp_min(1.e-30)[:,None]).round().clamp(-127,127)
    return code.to(torch.int8),scale


def grouped(d,index):
    pos=0
    for expert,count in enumerate(d["counts"].flatten().tolist()):
        if not count:
            continue
        for lo in range(pos,pos+count,4096):
            s=slice(lo,min(pos+count,lo+4096))
            yield expert,s,index[s]
        pos+=count
    assert pos==262144


def gains(d,order,scales):
    s=torch.empty(262144)
    s[order]=scales
    folded=s.view(-1,8)*d["probs"].float()*128.
    return folded.flatten()[order],factor(folded,float(d["down_ws"].float().abs().max()))


def rank_test(d):
    m=Metrics()
    raw=d["raw"]
    order=d["sorted"].flatten().long()
    assert torch.equal(order.sort().values,torch.arange(262144))
    tid=order//8
    exp=d["topk_ids"].flatten().long()[order]
    assert torch.equal(exp,torch.arange(128).repeat_interleave(d["counts"].flatten()))
    assert torch.equal(d["counts"].cumsum(0).flatten(),d["ends"].flatten())
    xc,xs=inputs(raw)
    channel=d["gate_ws"].float()/d["gain"]
    pack=d["gate_packed"].int().view(torch.float32)
    m.record("gate_scale",pack,channel)
    # The 64-bit conversion words supplied to Fixpipe are part of the
    # frozen input format. Use the projected scale represented by those words.
    act_codes=torch.empty_like(d["q"])
    act_scales=torch.empty(262144,dtype=torch.float32)
    actual=d["s"].reshape(-1)
    for expert,sl,t in grouped(d,tid):
        xref,sref=xc[t],xs[t]
        m.record("route_code",d["x"][sl],xref)
        m.record("route_scale",d["xs"].flatten()[sl],sref)
        gu=(int_mm(xref,d["gate_w"][expert]).float()*pack[expert]).half()
        m.record("gate_up",d["hidden"][sl],gu)
        code,scale=act(gu,sref,d["gain"])
        m.record("swiglu_code",d["q"][sl],code)
        m.record("swiglu_scale",actual[sl],scale)
        m.record("swiglu_restored",d["q"][sl].float()*actual[sl,None],code.float()*scale[:,None])
        act_codes[sl],act_scales[sl]=code,scale
    folded,gain=gains(d,order,actual)
    full,shift=gains(d,order,act_scales)
    m.record("route_weighted_scale",folded,full)
    m.record("shared_gain",gain,shift)
    exact=torch.zeros((32768,2048),dtype=torch.int32)
    propagated=torch.zeros_like(exact)
    for e,s,t in grouped(d,tid):
        w=d["down_packed"][e].permute(1,3,0,2).reshape(384,2048)
        ws=d["down_ws"][e].float()
        raw_down=int_mm(d["q"][s],w)
        alt=raw_down.clone()
        changed=(d["q"][s]!=act_codes[s]).any(1)
        if changed.any():
            alt[changed]=int_mm(act_codes[s][changed],w)
        local=(raw_down.float()/128.).half().float()*folded[s,None]*ws
        ref=(alt.float()/128.).half().float()*full[s,None]*ws
        m.record("down_recomputed_propagation",local,ref)
        for dst,contribution,integer_gain in ((exact,local,gain[t]),(propagated,ref,shift[t])):
            code=(contribution*integer_gain[:,None]).round()
            assert code.abs().max() < 2**28
            # At most 8 contributions. INT32 add is exact for this bound.
            dst.index_add_(0,t,code.to(torch.int32))
    local=(exact.float()/gain[:,None]).bfloat16()
    ref=(propagated.float()/shift[:,None]).bfloat16()
    m.record("local_same_activations",d["partial"],local)
    m.record("local_propagated",d["partial"],ref)
    return m.report(),local,ref


@torch.inference_mode()
def layer_test(folder,layer):
    actual=[]
    predicted=[]
    ranks=[]
    for rank in (0,1):
        data=as_cpu(folder/f"rank{rank}/layer{layer}.pt")
        fields,part,ref=rank_test(data)
        ranks.append(fields)
        actual.append(part)
        predicted.append(ref)
        if not rank:
            truth=data["output"]
            left=data["partial"]
        else:
            assert torch.equal(truth.view(torch.int16),data["output"].view(torch.int16))
            assert torch.equal(truth.view(torch.int16),(left+data["partial"]).view(torch.int16))
    m=Metrics()
    m.record("tp_same_activations",truth,actual[0]+actual[1])
    m.record("tp_propagated",truth,predicted[0]+predicted[1])
    tp=m.report()
    worst=max(v["l2"] for part in [*ranks,tp] for v in part.values())
    return dict(layer=layer,ranks=ranks,tp=tp,worst_l2=worst,transport_exact=True)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("routes",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--layers",nargs="+",type=int,default=[20,0,2,47])
    a=cli.parse_args()
    assert not a.output.exists()
    report=[]
    for layer in a.layers:
        row=layer_test(a.routes,layer)
        report.append(row)
        a.output.write_text(json.dumps(report,indent=2)+"\n")
        print("CPU_MLP",layer,row["worst_l2"],row["tp"],flush=True)
    assert max(r["worst_l2"] for r in report)<.01
