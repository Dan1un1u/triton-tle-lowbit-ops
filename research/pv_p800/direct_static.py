"""Independent algorithm screen starting from real BF16 before page encoding.

Four cache policies are evaluated on the SAME queried rows. The integer point
products can be accumulated exactly by CPU FP32 (bound 128*127**2). Softmax
uses an unanchored stable FP32 definition for every arm in this diagnostic.
This is not timing, implementation L2 or a floating substitute on the P800.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from collections import defaultdict
import json
import math

import torch
from algorithm import KEY,VALUE,table


def quant(x):
    step=x.abs().amax(-1,keepdim=True)/127.
    step[step==0.]=1.
    return (x/step).round().clamp(-127,127),step


def score(folder,domain,layer,sk,sv,banks,explain=False):
    bases=folder/("original-"+domain)
    stage=folder/("calibrate-"+domain)
    records=[torch.load(bases/f"chunk-{j*48+layer}.pt",map_location="cpu",weights_only=True)
             for j in range(4)]
    assert [d["index"] for d in records]==[j*48+layer for j in range(4)]
    frame=torch.load(stage/f"tail-layer-{144+layer}.pt",map_location="cpu",weights_only=True)
    assert frame["layer"]==layer and frame["q"].shape==(32,8192,128)
    q=records[-1]["q"].transpose(0,1).contiguous()
    k,v=(torch.cat([d[t] for d in records],dim=0).transpose(0,1).contiguous() for t in ("k","v"))
    assert all(x.dtype==torch.bfloat16 and x.isfinite().all() for x in (q,k,v))
    qc=q.view(4,-1,128)
    qp=frame["q"].reshape(4,-1,128)
    qi=frame["qs"].view(4,-1,1)
    layout=torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    order=layout[torch.argsort(frame["inverse"].long().flatten())].view(-1,64)
    rows={}
    stats=defaultdict(lambda:[0.,0.])
    size=banks*64
    for head in range(4):
        loc=[(((13*b+3*head)%16)*32+head*8+(5*b+2*head+b//16)%8)*8+(b+3*head+b//8)%8
             for b in range(banks)]
        choice=order[loc].flatten()-head*65536
        assert choice.min()>=0 and choice.max()<65536 and len(choice.unique())==size
        real=qc[head].float()
        keys=k[head].float()
        values=v[head].float()
        base_v=frame["v"][head].float()
        ks=frame["ks"][head,:,None]
        dyn_k=frame["k"][head].float()
        dyn_q=qp[head].float()
        qs=qi[head]
        checks={}
        def verify(name,a,b,limit):
            error=float((a-b).double().norm()/b.double().norm().clamp_min(1.e-18))
            assert error<limit,(domain,layer,head,name,error)
            checks[name]=error
        # Check the pre/post correspondence on every token, respecting the
        # deployed format and independent hardware rounding of ties.
        q0,qs0=quant(real)
        k0,ks0=quant(keys)
        v0,vs0=quant(values)
        verify("qstep",qs,qs0*(128**-.5),1.e-5)
        verify("kstep",ks,ks0,1.e-5)
        verify("qcode",dyn_q,q0,.002)
        verify("kcode",dyn_k,k0,.002)
        verify("value",base_v,(v0*vs0).bfloat16().float(),.003)

        # Static K scales are folded into Q before choosing its row step.
        # The historical double-encoding control starts from the dynamic cache.
        skh=sk[layer,head]
        svh=sv[layer,head]
        kfull=(keys/skh).round().clamp(-127,127)
        kdouble=(dyn_k*ks/skh).round().clamp(-127,127)
        qfull,qstep=quant(real[choice]*skh/(128**.5))
        qdouble,qstep2=quant(dyn_q[choice]*qs[choice]*skh)
        def soft(code,scale,keys,kstep=1.):
            assert code.abs().max()<=127 and keys.abs().max()<=127
            mask=torch.arange(32768)[None,:]>24576+(choice%8192)[:,None]
            return torch.softmax(((code@keys.T)*scale*kstep).masked_fill(mask,-torch.inf),1)
        main=soft(dyn_q[choice],qs[choice],dyn_k,ks.T)
        direct=soft(qfull,qstep,kfull)
        second=soft(qdouble,qstep2,kdouble)

        # Three V counterfactuals that all start before physical page encoding.
        fixed=(values/svh).round().clamp(-127,127)
        offset=(fixed[:8192].mean(0)*.9375).round()
        restored=(fixed-offset).clamp(-128,127)*svh+offset*svh
        prof=values[256:8192]
        mu=prof.mean(0)
        step=(prof-mu).abs().amax(0).clamp_min(1.e-6)*(1.4/127.)
        channel=((values-mu)/step).round().clamp(-128,127)*step+mu
        target=main@base_v
        def record(key,out,reference=target):
            diff=(out-reference).square().sum(dtype=torch.float64)
            norm=reference.square().sum(dtype=torch.float64)
            assert math.isfinite(float(diff)) and float(norm)>0
            stats[key][0]+=float(diff)
            stats[key][1]+=float(norm)
            return math.sqrt(float(diff/norm))
        measured={}
        for name,out in (
            ("static_k_direct",direct@base_v),
            ("static_k_double",second@base_v),
            ("static_v_direct",main@(fixed*svh)),
            ("static_v_center",main@restored),
            ("prefix_v_center",main@channel),
            ("static_kv_center",direct@restored),
        ):
            measured[name]=record(name,out)
        if explain:
            # Deliberately separate floating-input CPU counterfactual. It is
            # never used by a P800 kernel or included in a speedup figure.
            live=torch.arange(32768)[None,:]<=24576+(choice%8192)[:,None]
            weights=torch.softmax(((real[choice] @ keys.T)/(128**.5)).masked_fill(~live,-torch.inf),1)
            ideal=weights@values
            rescaled=soft(qdouble,qstep2,kfull)
            key_only=soft(qfull,qstep,kdouble)
            for name,out in (
                ("fold_q_only",key_only@base_v),
                ("encode_k_only",rescaled@base_v),
            ):
                measured[name]=record(name,out)
            # Under a common fixed QKV input measure distance to BF16 inputs
            # with CPU FP32 arithmetic. No reloaded BF model, no model metric.
            for name,out in (
                ("dynamic",target),
                ("static_kv",direct@restored),
                ("static_k",direct@base_v),
                ("static_k_double",second@base_v),
                ("static_v",main@restored),
                ("prefix_v",main@channel),
                ("v_dynamic_only",weights@base_v),
                ("qk_dynamic_only",main@values),
            ):
                measured[name+"_vs_pre_cache"]=record(name+"_vs_pre_cache",out,ideal)
        rows[head]=dict(rows=size,checks=checks,delta=measured,
            k_clip=float((keys.abs()>skh*127).float().mean()),
            v_clip=float((values.abs()>svh*127).float().mean()),
            center_extra=float(((fixed-offset).abs()>127).float().mean()))
    return dict(sums=dict(stats),heads=rows)


def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("domains",nargs="+")
    ap.add_argument("--explain",action="store_true")
    ap.add_argument("--workers",type=int,default=1)
    ap.add_argument("--rank",type=int,default=0)
    ap.add_argument("--banks",type=int,default=4)
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--root",type=Path,default=Path("."))
    args=ap.parse_args()
    assert 0<=args.rank<args.workers<=48 and 0<args.banks<=16
    torch.set_num_threads(args.threads)
    sk=table("keyScale1/dev_k.json",KEY,"ranks","scale")
    sv=table("vcal1/dev_scale.json",VALUE,"rows","quantized")
    for domain in args.domains:
        assert domain.isalpha()
        prefix="basis" if args.explain else "direct"
        out=Path(f"{prefix}-{domain}-{args.rank}-of-{args.workers}.json")
        result=dict(domain=domain,workers=args.workers,rank=args.rank,banks=args.banks,
                    source=sha256(Path(__file__).read_bytes()).hexdigest(),
                    key_table=KEY,value_table=VALUE,layers={})
        for idx in range(args.rank,48,args.workers):
            row=score(args.root,domain,idx,sk,sv,args.banks,args.explain)
            result["layers"][idx]=row
            print("DIRECT_KV",domain,idx,{k:round(math.sqrt(a/b),6) for k,(a,b) in row["sums"].items()},flush=True)
            out.write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    main()
