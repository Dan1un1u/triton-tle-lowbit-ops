"""Join CPU support geometry to *separate* command service measurements.

Histograms come from real 16-bank task pairs. The prepacked device probes
use another subset. No arithmetic combination is a production wall time.
"""
import argparse
import json
from math import isclose
from pathlib import Path
from statistics import median

import numpy as np

from exception_summary import read, sha


def shapes(trace,base,partitioned):
    assert trace["panels"]==12 and trace["repeats"]==64 and trace["board"]==base["board"]
    assert trace["sources"]==base["sources"] and set(trace["results"])=={"144","191"}
    if partitioned:
        points={(0,0)}|{(1,i)for i in range(0,640,64)}|{(a,i)for a in (2,3)for i in range(64,640,64)}
    else:
        points={(0,640),(1,0)}|{(a,n)for a in (2,3)for n in (32,64,96,128,192,256,384,512,640)}
    summary={}
    for layer,record in trace["results"].items():
        arms={k:{} for k in (1,2,4,8)}
        for row in record["records"]:
            b=row["batch"]
            key=(row["arm"],row["columns"])
            assert key not in arms[b]
            assert len(row["cycles"])==9 and min(row["cycles"])>0
            assert row["median"]==median(row["cycles"]) and 0<=row["max_l2"]<1.e-4
            arms[b][key]=row["median"]
        detail={}
        for b,entries in arms.items():
            assert set(entries)==points
            base_fp=entries[0,0 if partitioned else 640]
            base_int=entries[1,0]
            dims=sorted(w for a,w in entries if a==2)
            costs=[entries[3,w] for w in dims]
            assert base_fp>base_int
            detail[b]=dict(fp=base_fp,integer=base_int,columns=dims,
               alternating=[entries[2,w] for w in dims],grouped=costs,
               separate_int=[entries[1,w]for w in dims] if partitioned else [],
               remaining=[(base_fp-c)/(base_fp-base_int) for c in costs])
        summary[layer]=detail
    return dict(raw=trace,summary=summary)


def area(record,exact):
    assert record["schemes"]==["private","balance","mass"] and record["k"]==[0,64,128,256,384,512]
    assert record["banks"]==[1,2,4,8,16] and record["limits"]==[1,16,64,256,1024]
    assert set(map(int,record["rows"]))==set(range(96,192))
    rows=[record["rows"][str(i)]for i in range(96,192)]
    assert len(set(r["source"]for r in rows))==96
    assert sum(r["rows"]for r in rows)==exact["rows"]
    energy=np.array([r["energy"] for r in rows])
    assert isclose(float(energy.sum()),exact["energy"],rel_tol=1.e-7)
    loss=np.array([r["estimates"] for r in rows])
    assert loss.shape==(96,3,6) and (loss>=0.).all() and np.isfinite(loss).all()
    assert (loss[:,:,0]==loss[:,:1,0]).all()
    assert isclose((loss[:,0,0].sum()/energy.sum())**.5,exact["choices"]["prefix"]["pooled_l2"][-1],rel_tol=1.e-5)
    domains={}
    for name,lo,hi in (("24576",0,48),("32768",48,96),("all",0,96)):
        domains[name]={}
        for i,k in enumerate(record["schemes"]):
            x=loss[lo:hi,i,:]
            r=np.sqrt(x/energy[lo:hi,None])
            domains[name][k]=dict(pooled=np.sqrt(x.sum(0)/energy[lo:hi].sum()).tolist(),
                max=r.max(0).tolist(),failures=(r>=.01).sum(0).tolist())
    hist=np.array(record["hist"])
    assert hist.shape==(5,5,641) and (hist>=0).all()
    size=np.arange(641)
    sharing={}
    for cutoff,cnts in zip(record["limits"],hist):
        stats={}
        prev=0.
        for banks,dist in zip(record["banks"],cnts):
            count=int(dist.sum())
            assert count==96*4*24*16//banks
            mean=float(dist@size/count)
            assert prev<=mean<=min(640,banks*cutoff)
            prev=mean
            stats[banks]=dict(panels=count,mean=mean,
                p50=int(np.searchsorted(dist.cumsum(),count*.5)),
                p90=int(np.searchsorted(dist.cumsum(),count*.9)),
                mean_padded=float(dist@((size+31)//32*32)/count),
                over256=float(dist[257:].sum()/count))
        sharing[cutoff]=stats
    return dict(counts=record["k"],subsets=domains,exception_union=sharing)


def releases(doc,visits):
    assert doc["source"]=="p800_history_640_depth3" and doc["board"]==visits["board"]
    assert set(doc["symbols"])=={"ordinary","pv","qk","both"} and len(set(doc["symbols"].values()))==4
    assert doc["symbols"]["ordinary"]==visits["binaries"]["pinned"]
    assert set(map(int,doc["rows"]))==set(range(96,192))
    per={}
    for idx,item in doc["rows"].items():
        assert item["before_after"] and set(item["timing"])==set(doc["symbols"])
        for name,r in item["timing"].items():
            timings=r["samples_ms"]
            assert len(timings)==9 and min(timings)>0 and r["ms"]==median(timings)
        per[int(idx)]={k:v["ms"] for k,v in item["timing"].items()}
    sums={lab:{k:sum(per[i][k] for i in range(lo,hi)) for k in doc["symbols"]}
          for lab,lo,hi in (("24576",96,144),("32768",144,192),("total",96,192))}
    return dict(symbols=doc["symbols"],board=doc["board"],medians_ms=per,sums_ms=sums,
                matched_before_after=len(per))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",type=Path)
    p.add_argument("evidence",type=Path)
    args=p.parse_args()
    base=read(args.evidence/"exceptions.json")["timing"]
    control=read(args.evidence/"selection.json")["inputs"]
    proof=dict(domains={},timing={})
    for tag in ("base","repeat","tables"):
        path=args.runs/"rowgauge"/f"cols-{tag}.json"
        doc=read(path)
        if tag=="base":
            assert all(doc["rows"][i]["source"]==b for i,b in base["sources"].items())
        row=area(doc,control[tag])
        proof["domains"][tag]=dict(source=sha(path),**row)
        print(tag, [round(x*100,3)for x in row["subsets"]["all"]["mass"]["pooled"]])
    for label,rel in (("extra","queue1/exception-queue.json"),("split","splitP1/column-clocks.json")):
        path=args.runs/rel
        rows=shapes(read(path),base,label=="split")
        proof["timing"][label]=dict(source=sha(path),**rows)
        print(label,"191/group2",[round(y,1) for y in rows["summary"]["191"][2]["grouped"]])
    path=args.runs/"ret-ordinary/all.json"
    proof["release"]=dict(source=sha(path),**releases(read(path),read(args.evidence/"visit.json")))
    print("release",proof["release"]["sums_ms"]["total"])
    (args.evidence/"columns.json").write_bytes((json.dumps(proof,allow_nan=False,separators=(",",":"))+"\n").encode())
