"""Isolate the 32K score ABI on the calibration capture, without using any labels.

This deliberately holds PV and the Softmax reduction in FP32. It diagnoses the
effect of the score interchange and does not pretend to be a kernel reference.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

import tables


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def digest(t):
    return sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def matrix(data):
    return torch.tensor(data["values"],dtype=torch.bfloat16).float()


@torch.inference_mode()
def measure(root, rank, layer, kt, vt, queries):
    source=root/f"pv-r{rank}"
    saved=load(source/f"rows-{layer}-32768.pt")
    assert torch.equal(saved["index"],torch.arange(8192))
    k=load(source/f"key-{layer}.pt")
    v=load(source/f"value-{layer}.pt")
    assert k.shape==v.shape==(32768,2,128)
    assert k.dtype==v.dtype==torch.bfloat16
    sk=matrix(kt)
    sv=matrix(vt)
    assert kt["activation"]==digest(k)
    for vec,scale in ((k,sk),(v,sv)):
        expected=(vec.float().abs().amax(dim=0)/127.).bfloat16()
        assert digest(scale.bfloat16())==digest(expected)
    q=saved["query"]
    assert q.shape==(8192,16,128) and q.dtype==torch.bfloat16
    points=torch.arange(queries)*8191//(queries-1)
    unmasked=torch.arange(32768)[None,:] <= points[:,None]+24576
    results={}
    count=0
    for group in (0,1):
        scale=sk[group]
        original_k=k[:,group].float().contiguous()
        original_v=v[:,group].float().contiguous()
        kc=(original_k/scale).round().clamp(-127,127)
        vc=(original_v/sv[group]).round().clamp(-127,127)
        vs=vc*sv[group]
        for h in range(group*8, group*8+8):
            query=q[points,h].float()
            x=query*scale
            step=x.abs().amax(-1,keepdim=True)/127.
            code=(x/step.clamp_min(1.e-30)).round().clamp(-127,127)
            dot=code@kc.T
            factor=128**-.5
            def proj(score,values):
                return score.masked_fill(~unmasked,-torch.inf).softmax(-1)@values
            raw_scores=query@original_k.T*factor
            ref=proj(raw_scores,original_v)
            exact=proj(dot*(step*factor),vs)
            estimates={"raw":ref,"v_only":proj(raw_scores,vs),
                       "k_only":proj(query@(kc*scale).T*factor,original_v),
                       "int8_qk_full":exact}
            for unit in (64,512,1024):
                scores=dot/unit
                sat=0
                key="fp16" if unit==64 else "s8_"+str(unit)
                if unit!=64:
                    unbounded=scores.round()
                    scores=unbounded.clamp(-128,127)
                    sat=int(((unbounded!=scores)&unmasked).sum())
                estimates[key]=proj((scores.half()*(step*(unit*factor)).half()).float(),vs)
                r=results.setdefault(key,{"clipped":0})
                r["clipped"]+=sat
            count+=int(unmasked.sum())
            for key,estimate in estimates.items():
                r=results.setdefault(key,{})
                for metric,vec in (("error_raw",estimate-ref),("error_full",estimate-exact),
                                   ("norm",estimate)):
                    r[metric]=r.get(metric,0.)+float(vec.double().square().sum())
    return dict(rank=rank,layer=layer,valid=count,results=results)


def summarize(rows):
    assert len(rows)==len({(row["layer"],row["rank"]) for row in rows})
    result={}
    for name in rows[0]["results"]:
        stats={k:sum(r["results"][name][k] for r in rows) for k in rows[0]["results"][name]}
        for k,den in (("error_raw","raw"),("error_full","int8_qk_full")):
            base=sum(r["results"][den]["norm"] for r in rows)
            stats[k+"_l2"]=math.sqrt(stats[k]/base)
        result[name]=stats
    return dict(rows=rows,overall=result,valid=sum(z["valid"] for z in rows))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture",type=Path)
    parser.add_argument("assets",type=Path)
    parser.add_argument("save",type=Path)
    parser.add_argument("--queries",type=int,default=48)
    parser.add_argument("--threads",type=int,default=6)
    arg=parser.parse_args()
    assert 2<=arg.queries<=256 and 1<=arg.threads<=16
    torch.set_num_threads(arg.threads)
    assert sha256((arg.capture/"c8-result.json").read_bytes()).hexdigest()==tables.CAPTURE
    files=tables.check_files(arg.assets)
    k,v=[json.loads(p.read_bytes()) for p in files]
    rows=[]
    for lid in range(48):
        for rank in (0,1):
            row=measure(arg.capture,rank,lid,k["ranks"][rank][lid],v["rows"][rank][lid],arg.queries)
            rows.append(row)
        print("SCORE",lid,flush=True)
    info=dict(development=tables.CAPTURE,queries=arg.queries,**summarize(rows))
    arg.save.write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    for name,val in info["overall"].items():
        print(name,val["error_raw_l2"],val["error_full_l2"],val.get("clipped",0))
