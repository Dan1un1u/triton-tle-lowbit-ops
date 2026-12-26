"""32K speed and accuracy. Reuse T150's 20k draw scheme within shard/task.

The raw vLLM JSON stays private. This script can also be run offline using
the compact ledger (no prompt, generated text, weights, or account details).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from evidence import natural, METRICS, DOMAINS

N=20000
SEED=261226


def ledger(items):
    sources={}
    rows=[]
    for tag,source in items:
        assert tag not in sources
        info,observations=natural(source)
        sources[tag]=info
        for i,sample in enumerate(observations):
            meta={k:sample[k] for k in ("index","shard","domain","input_hash")}
            if len(rows)<=i:
                rows.append(dict(meta=meta,measurements={}))
            assert rows[i]["meta"]==meta
            score=sample["score"]
            metric="fields" if sample["domain"]=="lookup" else "token_f1"
            assert isinstance(score["correct"],bool) and 0<=score[metric]<=1
            row=dict(correct=int(score["correct"]),response_tokens=score["response_tokens"],
                     metric=score[metric],graph_replays=sample["graph_replays"],
                     digest=sample["output_token_sha256"])
            assert 1<=row["response_tokens"]<=128 and len(row["digest"])==64
            row["seconds"]=[sample[name] for name in METRICS]
            if "prefill_repair_copy" in sample:
                row["repairs"]=[sample["prefill_repair_copy"]["windows"].get(str(k*8192),0) for k in range(1,5)]
            rows[i]["measurements"][tag]=row
    assert len({i["board"] for i in sources.values()})==1
    assert len({i["version"] for i in sources.values()})==1
    return dict(sources=sources,observations=rows)


def ci(x):
    return np.percentile(x,[2.5,97.5]).tolist()


def summarize(data, *, primary=("bf16", "w8a8")):
    rows=data["observations"]
    assert len(rows)==384 and len({x["meta"]["input_hash"] for x in rows})==384
    assert all((s["meta"]["shard"],s["meta"]["index"])==divmod(i,64) for i,s in enumerate(rows))
    tags=list(data["sources"])
    assert len(primary)==2 and tags[:2]==list(primary)
    assert all(set(x["measurements"])==set(tags) for x in rows)
    domains=np.array([x["meta"]["domain"] for x in rows])
    shards=np.array([x["meta"]["shard"] for x in rows])
    rng=np.random.default_rng(SEED)
    boot={}
    for domain,total in DOMAINS.items():
        groups=[np.flatnonzero((domains==domain)&(shards==s)) for s in range(6)]
        assert all(len(group)==total//6 for group in groups)
        boot[domain]=np.hstack([rng.choice(group,(N,len(group))) for group in groups])
    joint=np.hstack(list(boot.values()))
    values={}
    arms={}
    for tag in tags:
        obs=[r["measurements"][tag] for r in rows]
        assert all(s["graph_replays"]==127 for s in obs)
        speed=np.asarray([s["seconds"] for s in obs],dtype=np.float64)
        assert speed.shape==(384,3) and np.all(np.isfinite(speed)&(speed>0))
        hits=np.array([s["correct"] for s in obs],dtype=np.float64)
        metric=np.array([s["metric"] for s in obs])
        assert set(hits)<={0.,1.}
        eq=np.array([s["digest"] for s in obs])
        values[tag]=(speed,hits,metric,eq)
        quality={}
        for key in DOMAINS:
            mask=domains==key
            quality[key]=dict(exact=int(hits[mask].sum()),n=int(mask.sum()),
             **{"fields" if key=="lookup" else "token_f1":float(metric[mask].mean())})
        src=data["sources"][tag]
        macro=sum(x["exact"]/x["n"] for x in quality.values())/3.
        assert math.isclose(src["quality"]["equal_task"],macro,abs_tol=1.e-9)
        for j,key in enumerate(METRICS):
            assert math.isclose(src["means"][key],speed[:,j].mean(),abs_tol=1.e-9)
        arms[tag]=dict(board=src["board"],source=src["source"],binary=src.get("k640"),
                       version=src["version"],quality=quality,exact=int(hits.sum()),macro=macro,
                       no_eos=sum(s["response_tokens"]==128 for s in obs),means=speed.mean(0).tolist(),
                       p50=np.median(speed,axis=0).tolist(),p95=np.percentile(speed,95,axis=0).tolist(),
                       slowest=speed.max(0).tolist())
    pairs={}
    for a,tag in enumerate(tags):
        for base in tags[:a]:
            x,old,old_q,old_tokens=values[base]
            y,new,new_q,new_tokens=values[tag]
            entry={}
            for j,key in enumerate(METRICS):
                before,after=x[:,j],y[:,j]
                ratios=before[joint].sum(axis=1)/after[joint].sum(axis=1)
                entry[key]=dict(mean_ratio=float(before.sum()/after.sum()),ci95=ci(ratios),
                        median_ratio=float(np.median(before)/np.median(after)),wins=int((before>after).sum()),
                        mean_saved_ms=float(1000*(before-after).mean()),
                        by_shard=[float(before[shards==s].sum()/after[shards==s].sum()) for s in range(6)])
            diff=new-old
            entry["macro"]=dict(delta=arms[tag]["macro"]-arms[base]["macro"],
               ci95=ci(np.mean([diff[idx].mean(1) for idx in boot.values()],axis=0)),
               won=int((diff>0).sum()),lost=int((diff<0).sum()),
               same_128_token_sequences=int((new_tokens==old_tokens).sum()))
            for key,idx in boot.items():
                mask=domains==key
                delta=new_q-old_q
                entry[key]=dict(exact_delta=float(diff[mask].mean()),ci95=ci(diff[idx].mean(axis=1)),
                       won=int((diff[mask]>0).sum()),lost=int((diff[mask]<0).sum()),
                       metric_delta=float(delta[mask].mean()),metric_ci95=ci(delta[idx].mean(axis=1)))
            pairs[f"{tag}_vs_{base}"]=entry
    return dict(samples=384,columns=METRICS,paired_bootstrap=dict(n=N,seed=SEED,strata="shard+task"),
                arms=arms,paired=pairs)


def write(dst,record,indent=None):
    dst.write_bytes((json.dumps(record,allow_nan=False,indent=indent,separators=(',',':') if not indent else None)+'\n').encode())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("ledger",type=Path)
    p.add_argument("result",type=Path)
    p.add_argument("inputs",nargs="*",help="bf16=... w8a8=... frozen=... candidate=... or no inputs to rescore")
    args=p.parse_args()
    if args.inputs:
        table=ledger((k,Path(v)) for k,v in (s.split("=",1) for s in args.inputs))
        write(args.ledger,table)
    else:
        table=json.loads(args.ledger.read_bytes())
    answer=summarize(table)
    write(args.result,answer,2)
    for label,item in answer["arms"].items():
        print(label,"mean s",item["means"],"macro",item["macro"],"correct",item["exact"])
