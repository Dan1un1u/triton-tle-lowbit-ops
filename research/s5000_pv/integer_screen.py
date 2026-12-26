"""CPU-only P quantization diagnostics on untouched real INT8 QKV.

The signed integer accumulator changes units by a power of two. A new record
logit can reduce its magnitude. A run of small pages can also increase it.
No stochastic rounding, sampling of keys, or changes to the FP32 denominator.
"""
import argparse
import math
import json
from pathlib import Path

import torch
from screen import numbered, configure


@torch.inference_mode()
def sample(layer,n,ctx=32768):
    h=torch.load(f"/fixtures/prefill-kv{ctx}-layer{layer}.pt",weights_only=True,map_location="cpu")
    rows=(torch.arange(n)*8192//n+8192//(2*n)).repeat_interleave(8)
    idx=torch.arange(ctx)
    end=(ctx-8192+rows//480*480)//64
    valid=idx[None,:]<=(ctx-8192+rows[:,None])
    active=(idx[None,:]>=64) & (idx[None,:]<64*end[:,None])
    flags=["shared","page"]+["s"+str(i) for i in (8,16,32,64)]+["sum"+str(i) for i in (16,32,64)]
    total={k:dict(err2=0.,turns=0,total=0,max_acc=0.) for k in flags}
    norm=0.
    for kv in range(4):
        start=kv*8
        q=h["q"][rows[::8],start:start+8].view(-1,128).float()
        qs=h["q_scale"][rows[::8],start:start+8].reshape(-1,1)
        k=numbered(h,"k",kv)
        ks=h["k_scale"][:,:,kv].reshape(1,ctx)
        v=numbered(h,"v",kv)*h["v_scale"][:,:,kv].reshape(-1,1)
        d,c=configure(v)
        z=((v-c)/d).round().clamp(-127,127)
        logits=((q@k.T)*(ks*(h["softmax_scale"]*math.log2(math.e))))*qs
        logits.masked_fill_(~valid,-torch.inf)
        true_max=logits.amax(1,keepdim=True)
        p=torch.exp2(logits-true_max)
        denom=p.sum(1,keepdim=True)
        y=(p@v.half().float())/denom
        norm+=y.square().sum().item()
        tail=p.masked_fill(active,0)
        prefix=(tail@v.half().float())/denom
        bias=((p-tail).sum(1,keepdim=True)/denom)*c
        logs=logits.view(len(q),-1,64)
        left=math.log2(127.)
        hi=logs.amax(-1)
        mass8=torch.logsumexp(logs.reshape(len(q),-1,8,8)*math.log(2.),-1).amax(-1)*math.log2(math.e)
        zt=z.reshape(-1,64,128)
        for flag in flags:
            m=total[flag]
            target=mass8 if flag.startswith("sum") else hi
            if flag in ("page","shared"):
                pmax=target[:,1:].clone()
                if flag=="shared":
                    pmax=pmax.cummax(1).values
                base=pmax-left
                base.masked_fill_(~active[:,64::64],0.)
                w=torch.exp2(logs[:,1:]-base[:,:,None]).round().clamp(0,127)
                p8=(w*torch.exp2(base-true_max)[:,:,None]).reshape(len(q),-1)
                p8.masked_fill_(~active[:,64:],0)
                estimate=prefix+bias+(p8@z[64:])*d/denom
            else:
                floor=math.log2(float(flag.lstrip("sum")))
                anchor=target[:,1:2]-left
                acc=torch.zeros((len(q),128),dtype=torch.float32)
                den=torch.zeros_like(anchor)
                maximum=torch.zeros(())
                for j in range(1,int(end.max())):
                    on=j<end[:,None]
                    peak=target[:,j:j+1]
                    delta=peak-anchor
                    shift=(delta-left).ceil()
                    shift=torch.maximum(shift, torch.log2(den.clamp(min=1.)/2097152.).ceil())
                    shift=torch.where(((delta>left)|(delta<floor))&on,shift,0.)
                    anchor=anchor+shift
                    corr=torch.exp2(-shift)
                    weights=torch.exp2(logs[:,j]-anchor).masked_fill_(~on,0.)
                    den=den*corr+weights.sum(1,keepdim=True)
                    acc=(acc*corr).round()+(weights.round().clamp(0,127)@zt[j])
                    m["turns"]+=int((shift!=0).sum())
                    m["total"]+=int(on.sum())
                    maximum=torch.maximum(maximum,acc.abs().amax())
                m["max_acc"]=max(m["max_acc"],float(maximum))
                estimate=prefix+bias+acc*d*torch.exp2(anchor-true_max)/denom
            e=float((estimate-y).square().sum())
            m["err2"]+=e
    for m in total.values():
        m.update(relative_l2=math.sqrt(m["err2"]/norm),rebase_rate=m["turns"]/max(m["total"],1))
        assert m["max_acc"]<2147483648
    print(layer,{k:(round(v["relative_l2"],5),round(v["rebase_rate"],3)) for k,v in total.items()},flush=True)
    return dict(layer=layer,rows_per_head=n,context=ctx,norm=norm,options=total)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    parser.add_argument("--rows",type=int,default=16)
    args=parser.parse_args()
    torch.set_num_threads(4)
    data=[]
    for l in (47,23,0):
        data.append(sample(l,args.rows))
        args.output.write_text(json.dumps(data,indent=2,allow_nan=False))
