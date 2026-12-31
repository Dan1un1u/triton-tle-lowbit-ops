"""Intervals in ns. A duplicated HCCL API/device name owns one interval.

For each worker/step, group by the TopK consumer. Intersect active intervals
directly without treating two simultaneously active engines as serial work.
Only measured relative timestamps and phase labels leave the worker.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median
from trace_report import EXCLUDE, load, phase, account, summarize


def separate(intervals, begin, end):
    sums=Counter()
    events=sorted({begin,end,*[t for a,b,_ in intervals for t in (a,b)]})
    for a,b in zip(events,events[1:]):
        active={p for l,r,p in intervals if l<=a<r}
        dt=b-a
        if {"gate_up","swiglu"}<=active:
            sums["gate_swiglu"]+=dt
        if "swiglu" in active and "gate_up" not in active:
            sums["swiglu_only_vs_gate"]+=dt
        if "tp" in active:
            pair=active & {"down","restore","metadata"}
            sums["tp_with_down_chain" if pair else "tp_without_down_chain"]+=dt
            if "down" in active:
                sums["tp_with_down"]+=dt
        if not active:
            sums["gap"]+=dt
        if len(active)>1:
            sums["simultaneous"]+=dt
    return sums


def one(path,mode,example):
    rows=sorted(load(path),key=lambda r:r.start)
    ids=[i for i,r in enumerate(rows) if phase(r,())=="topk"]
    assert len(ids)==48 and example in range(len(ids))
    result=Counter()
    diagram=None
    for layer,index in enumerate(ids):
        i=next(k for k in range(index,-1,-1) if phase(rows[k],())=="post_norm")
        j=next(k for k in range(index+1,len(rows))
               if rows[k].name.startswith(("flagos_qkv_vector","moe_qkv_packed"))
               or phase(rows[k],())=="post_norm")
        group=[e for e in rows[i:j] if not EXCLUDE.match(e.name)]
        # AivKernel can have a second HCCL annotation with identical endpoints.
        parts=sorted({(e.start,e.stop,phase(e,())) for e in group})
        a=rows[i].start
        b=max(stop for _,stop,_ in parts)
        result["span"]+=b-a
        actual,exposed=account(parts,a,b)
        result["tp"]+=actual["tp"]
        result["swiglu"]+=actual["swiglu"]
        result.update(separate(parts,a,b))
        if mode=="prefill" and layer<len(ids)-1:
            assert rows[j].name.startswith(("flagos_qkv_vector","moe_qkv_packed"))
            result["qkv_consumer_47"]+=rows[j].stop-rows[j].start
        if layer==example:
            diagram=dict(layer=layer,span_ns=b-a,rows_ns=[[l-a,r-a,p] for l,r,p in parts])
    assert result["gate_swiglu"]+result["swiglu_only_vs_gate"]==result["swiglu"]
    assert result["tp"]==result["tp_with_down_chain"]+result["tp_without_down_chain"]
    audit=summarize(path,mode)
    assert round(audit["span_ms"]*1e6)==result["span"]
    return {"ms":{k:v/1e6 for k,v in result.items()},"diagram":diagram}


def report(root,example=20):
    out={}
    for mode,sub,keys in (("prefill","prefill-traces",("chunk1",)),
                          ("decode","traces/optimized",("step9","step57","step105"))):
        runs={}
        for rank in ("rank0","rank1"):
            for key in keys:
                paths=list((root/sub/rank/key).rglob("kernel_details.csv"))
                if len(paths)!=1:
                    raise ValueError((mode,rank,key,paths))
                runs[rank+"/"+key]=one(paths[0],mode,example)
        metrics=sorted(set.union(*(set(v["ms"]) for v in runs.values())))
        med={m:median(median(runs[rank+"/"+key]["ms"].get(m,0) for key in keys)
                      for rank in ("rank0","rank1")) for m in metrics}
        out[mode]=dict(median_ms=med,records=runs)
    return out


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable validation")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--example",type=int,default=20)
    a=p.parse_args()
    data=report(a.root,a.example)
    a.output.write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")
