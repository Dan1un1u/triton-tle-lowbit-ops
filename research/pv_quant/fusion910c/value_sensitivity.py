"""Offline static V scales. Fit only on route A's unlabeled calibration sample.

Test alternatives on a disjoint capture with identical upstream QKV.
Quantized-cache scores are simulated in FP32 except for the ABI's FP16 cast.
This diagnoses scale selection only and does not time a kernel.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from score_handoff import EXTERNAL, EXTERNAL_TOKENS, digest, load, matrix
import tables

# Include the unchanged scale. A retained maximum protects a rare V outlier.
TICKS = (0, -1, 1, -2, 2, -3, 3, -4, 4, -6, 6, -8, 8, -12, 12, -16, 16, 24, 32)
ARMS = ("mse", "projected", "expanded")


def capture(path, rank, layer, steps):
    root = path / f"pv-r{rank}"
    rows = load(root / f"rows-{layer}-32768.pt")
    assert torch.equal(rows["index"], torch.arange(8192))
    where = torch.arange(steps) * 8191 // (steps - 1)
    valid = torch.arange(32768)[None,:] <= 24576 + where[:,None]
    q = rows["query"]
    k, v = (load(root / f"{name}-{layer}.pt") for name in ("key", "value"))
    assert k.shape==v.shape==(32768,2,128) and q.shape==(8192,16,128)
    assert k.dtype==v.dtype==q.dtype==torch.bfloat16
    assert torch.isfinite(q[where]).all() and torch.isfinite(k).all() and torch.isfinite(v).all()
    return q[where].float(), k, v, valid


def reference(q, k, mask):
    return ((q @ k.T) * (128**-.5)).masked_fill_(~mask, -torch.inf).softmax(-1)


def qk(q,k,sk,mask):
    x = q * sk
    step = (x.abs().amax(-1, keepdim=True)/127.).clamp_min(1.e-30)
    dot = (x/step).round().clamp_(-127,127) @ (k/sk).round().clamp_(-127,127).T
    score = ((dot/64.).half() * (step*(64*128**-.5)).half()).float()
    return score.masked_fill_(~mask, -torch.inf).softmax(-1)


def apply_scale(v, scale):
    return (v / scale).round_().clamp_(-127,127).mul_(scale)


def group(raw_q, k, v, mask, g):
    q = raw_q[:,8*g:8*g+8].transpose(0,1).reshape(-1,128)
    return q, k[:,g].float().contiguous(), v[:,g].float().contiguous(), mask.repeat(8,1)


@torch.inference_mode()
def fit(data, rank, layer, entry):
    q, k, v, mask = capture(data, rank, layer, 16)
    base = matrix(entry)
    assert digest(v)==entry["raw"] and digest(base.bfloat16())==entry["quantized"]
    assert torch.equal((v.float().abs().amax(0)/127.).bfloat16(),base.bfloat16())
    out = {name:torch.empty_like(base) for name in ARMS}
    for g in (0,1):
        z,x,y,m = group(q,k,v,mask,g)
        prob = reference(z,x,m)
        coef = prob.square().sum(-1).mean()
        gains, err, obj = [], [], []
        for tick in TICKS:
            scale = (base[g] * (1+tick/128.)).bfloat16().float()
            assert (scale>0).all()
            delta = apply_scale(y,scale)-y
            mse = delta.square().mean(0)
            # The second term regularizes against selection for a few query heads.
            proj = (prob@delta).square().mean(0) + .5 * coef * mse
            gains.append(scale)
            err.append(mse)
            obj.append(proj)
        values=torch.stack(gains)
        for arm,errors in zip(ARMS,(err,obj,obj)):
            values_loss=torch.stack(errors)
            if arm=="expanded":
                values_loss[values<base[g]]=torch.inf
            rows=values_loss.argmin(0)
            out[arm][g]=values[rows,torch.arange(128)]
    return {arm:dict(raw=entry["raw"],quantized=digest(t.bfloat16()),values=t.tolist())
            for arm,t in out.items()}


@torch.inference_mode()
def validate(data, rank, layer, keys, table):
    q,k,v,mask = capture(data,rank,layer,48)
    sk=matrix(keys)
    results = {}
    for g in (0,1):
        z,x,y,m = group(q,k,v,mask,g)
        p=reference(z,x,m)
        deployed=qk(z,x,sk[g],m)
        raw=p@y
        for arm,entry in table.items():
            step=matrix(entry)[g]
            dec=apply_scale(y,step)
            result=results.setdefault(arm,dict(norm=0.,v=0.,combined=0.,cache=0.,
                                    value_norm=0.,saturations=0,channels_changed=0))
            result["norm"]+=float(raw.double().square().sum())
            result["v"]+=float((p@dec-raw).double().square().sum())
            result["combined"]+=float((deployed@dec-raw).double().square().sum())
            result["cache"]+=float((dec-y).double().square().sum())
            result["value_norm"]+=float(y.double().square().sum())
            result["saturations"]+=int(((y/step).round().abs()>127).sum())
            result["channels_changed"]+=int((step!=matrix(table["base"])[g]).sum())
    return results


def pin(path,dev):
    payload=(path/"c8-result.json").read_bytes()
    assert sha256(payload).hexdigest()==(tables.CAPTURE if dev else EXTERNAL)
    meta=json.loads(payload)
    assert meta["config"]["checkpoint_index_sha256"]==tables.CHECKPOINT
    assert meta["config"]["input_token_sha256"]==(tables.REQUEST if dev else EXTERNAL_TOKENS)


def run(args):
    torch.set_num_threads(args.threads)
    a,b=tables.check_files(args.assets)
    keys, source = json.loads(a.read_bytes())["ranks"],json.loads(b.read_bytes())
    pin(args.development,True)
    variants={arm:dict(source,policy=arm,rows=[[],[]]) for arm in ARMS}
    # Materialize and finalize all fitted tables before opening the second capture.
    for layer in range(48):
        for rank in (0,1):
            entries=fit(args.development,rank,layer,source["rows"][rank][layer])
            for arm in variants:
                variants[arm]["rows"][rank].append(entries[arm])
        print("FIT",layer,flush=True)
    ids={}
    for arm,table in variants.items():
        raw=json.dumps(table,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        ids[arm]=sha256(raw).hexdigest()
        with (args.output/(arm+".json")).open("xb") as w:
            w.write(raw)
    pin(args.second,False)
    rows=[]
    for layer in range(48):
        for rank in (0,1):
            feeds={arm:t["rows"][rank][layer] for arm,t in dict(variants,base=source).items()}
            result=validate(args.second,rank,layer,keys[rank][layer],feeds)
            rows.append(dict(layer=layer,rank=rank,results=result))
        print("VALIDATE",layer,flush=True)
    stats={}
    for arm in ("base",*ARMS):
        fields=[r["results"][arm] for r in rows]
        totals={field:sum(v[field] for v in fields) for field in fields[0]}
        row=stats[arm]=dict(totals)
        for name in ("cache","v","combined"):
            row[name+"_l2"]=(totals[name]/totals["value_norm" if name=="cache" else "norm"])**.5
            row[name+"_wins"]=sum(r["results"][arm][name]<r["results"]["base"][name] for r in rows)
        print("OFFLINE",arm,row["v_l2"],row["combined_l2"],row["saturations"],row["combined_wins"],flush=True)
    out=dict(development=tables.CAPTURE,study=EXTERNAL,scale_hashes=ids,stats=stats,rows=rows,
             candidate_ticks=TICKS,dev_queries=16,validation_queries=48)
    (args.output/"sensitivity.json").write_text(json.dumps(out,allow_nan=False,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    cli=argparse.ArgumentParser()
    for name in ("development","second","assets","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--threads",type=int,default=6)
    run(cli.parse_args())
