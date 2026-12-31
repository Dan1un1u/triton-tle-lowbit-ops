"""Independent PyTorch reference at a real, paired TP decode step.

Read only the eight experts selected by each real input. No device runtime or
probe code is reused. Report local and end-to-end discrepancies separately.
"""
from __future__ import annotations
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

from safetensors import safe_open
import torch


def quantize(values):
    x=values.float()
    scale=x.abs().amax(-1,keepdim=True)*(1./127.)
    code=(x/torch.where(scale==0,1.,scale)).round().clamp(-127,127).to(torch.int8)
    return code,scale.flatten()


def stats(x,y):
    assert x.dtype==y.dtype and x.shape==y.shape,(x.dtype,y.dtype,x.shape,y.shape)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    delta=x.double()-y.double()
    return {"n":y.numel(),"different":int((x!=y).sum()),
            "l2":float(delta.norm()/y.double().norm().clamp(min=1.e-30)),
            "max":float(delta.abs().max())}


def weight_reader(root,ctx):
    mapping=json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
    files={}
    def get(name):
        shard=mapping[name]
        assert Path(shard).name==shard
        if shard not in files:
            files[shard]=ctx.enter_context(safe_open(root/shard,framework="pt",device="cpu"))
        return files[shard].get_tensor(name)
    return get


def layer(get,i,rank,z):
    prefix=f"model.layers.{i}.mlp."
    logits=z["logits"]
    p=logits.float().softmax(-1)
    # Stable sort handles BF16 ties without relying on CPU topk's tie policy.
    ids=p.argsort(dim=-1,descending=True,stable=True)[:,:8]
    coeff=p.gather(1,ids)
    weights=(coeff/coeff.sum(-1,keepdim=True)).bfloat16()
    active=z["ids"].long().flatten()
    chosen,forward=active.sort(stable=True)
    order=forward.argsort()
    assert len(chosen.unique())==8
    assert torch.equal(z["route_ids"].flatten(),active)
    assert torch.equal(z["experts"],chosen)
    assert torch.equal(z["order"],order)
    assert torch.equal(z["prefix"],chosen.bincount(minlength=128).cumsum(0))
    assert torch.equal(z["down_input"],z["gate_code"])
    assert torch.equal(z["down_scale"],z["gate_scale"])
    assert torch.equal(z["weights"],z["prob"])
    code,row=quantize(z["input"])
    result=dict(pick=stats(z["prob"],weights),
                input_code=stats(z["x"],code.expand(8,-1)),input_scale=stats(z["rs"],row.expand(8)))
    # If probabilities tie, keep track of ranks separately, never hide a swap.
    result["selected_id"]=stats(z["ids"],ids.to(z["ids"].dtype))
    raw_gate,raw_down,scales,channels,matrices=[],[],[],[],[]
    section=slice(rank*384,(rank+1)*384)
    for k,expert in enumerate(chosen.tolist()):
        stem=prefix+f"experts.{expert}."
        def tensor(proj,suffix):
            t=get(stem+proj+"_proj."+suffix)
            assert t.dtype==(torch.int8 if suffix=="weight" else torch.bfloat16)
            return t
        gu=torch.cat([tensor(t,"weight")[section] for t in ("gate","up")])
        scales.append(torch.cat([tensor(t,"weight_scale")[section] for t in ("gate","up")]).view(-1))
        raw_gate.append(torch.mv(gu.int(),z["x"][k].int()))
        dw=tensor("down","weight")[:,section].contiguous().int()
        matrices.append(dw)
        raw_down.append(torch.mv(dw,z["down_input"][k].int()))
        channels.append(tensor("down","weight_scale").view(-1))
    g=torch.stack(raw_gate)
    result["gate_up_i32"]=stats(z["gate_raw"],g)
    a,b=(g.float()*z["rs"][:,None]*torch.stack(scales).float()).chunk(2,-1)
    activation=(a/(1+(-a).exp()))*b
    q,s=quantize(activation)
    result["act_code"]=stats(z["gate_code"],q)
    result["act_scale"]=stats(z["gate_scale"],s)
    result["swiglu_restored"]=stats(z["gate_code"].float()*z["gate_scale"][:,None],q.float()*s[:,None])
    d=torch.stack(raw_down)
    result["down_i32"]=stats(z["down_raw"],d)
    channels=torch.stack(channels).float()
    def merge(dot,scale,prob):
        projected=(dot.float()*scale[:,None]*channels).bfloat16()
        return (projected[order].float()*prob.view(-1,1).float()).sum(0,keepdim=True).bfloat16()
    same=merge(d,z["down_scale"],z["weights"])
    result["weighted_eight"]=stats(z["local"],same)
    # Propagate activation rounding through Down from the same actual route.
    propagated=torch.stack([torch.mv(m,q[t].int()) for t,m in enumerate(matrices)])
    e2e=merge(propagated,s,z["weights"])
    result["from_gate"]=stats(z["local"],e2e)
    return result,e2e


def check(args):
    rows=[torch.load(args.capture/f"rank{rank}.pt",map_location="cpu",weights_only=True) for rank in (0,1)]
    assert len(rows[0])==len(rows[1])==48
    ledger=[]
    with ExitStack() as ctx:
        get=weight_reader(args.model,ctx)
        for i in range(48):
            u,v=rows[0][i],rows[1][i]
            for k in ("input","logits","ids","prob","output"):
                assert torch.equal(u[k],v[k]),(i,k)
            a,y=layer(get,i,0,u)
            b,z=layer(get,i,1,v)
            merge=stats(u["output"],(u["local"].float()+v["local"].float()).bfloat16())
            from_gate=stats(u["output"],(y.float()+z.float()).bfloat16())
            ledger.append(dict(layer=i,rank0=a,rank1=b,tp=merge,complete=from_gate))
    stages={}
    for e in ledger:
        for label,parts in (("rank0",e["rank0"]),("rank1",e["rank1"]),("tp",{"tp":e["tp"],"all":e["complete"]})):
            for key,val in parts.items():
                rec=stages.setdefault(key,dict(n=0,different=0,l2=0,max=0))
                rec["n"]+=val["n"]
                rec["different"]+=val["different"]
                if val["l2"]>rec["l2"]:
                    rec.update(l2=val["l2"],worst=[e["layer"],label])
                rec["max"]=max(rec["max"],val["max"])
    with args.output.open("x") as out:
        json.dump(dict(reference="torch_cpu",layers=len(ledger),stages=stages,ledger=ledger),out)
    print(json.dumps(stages),flush=True)
    assert max(v["l2"] for v in stages.values())<0.01
    for key in ("selected_id","gate_up_i32","down_i32","tp"):
        assert stages[key]["different"]==0,key


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("model","capture","output"):
        p.add_argument(name,type=Path)
    check(p.parse_args())
