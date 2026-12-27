"""Public paired audit for variable lengths. Bootstrap within each domain."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean,median

from length_driver import C,CONTEXTS,METRICS,STEM

BASE=Path(__file__).resolve().parents[1]/"evidence"
from score_lengths import IO_MODES,move_counts
DOMAINS=("hotpot","squad","lookup")
FPS=("bf16","w8a8")


def row_ids(rows):
    return [(r["index"],r["domain"],r["source"],r["ctx"],r["input"],
             r["required"],r["source_tokens"]) for r in rows]


def canonical(doc,tag,control,known):
    n=doc["panel"]
    assert n in (48,96,192,240,384)
    assert doc["done"] and doc["board"]==control["board"] and doc["version"]==control["version"]
    assert doc["settings"]==control["settings"] and doc["mode"]==control["mode"]=="FULL_DECODE_ONLY"
    custom=tag not in FPS
    assert doc["arm"]==("portable" if custom else tag)
    if custom:
        assert doc.get("live_decode")==control.get("live_decode")
        assert doc.get("decode_native_counts")==control.get("decode_native_counts")
        assert doc["short"]==control["short"] and doc["k640"]==control["k640"]
    else:
        assert doc["weight"]==control["weight"]
    assert len(doc["warmups"])==(8 if custom else 6)
    assert all(math.isfinite(x) and x>0 for x in doc["warmups"])
    assert 0<doc["preheat_s"] and 0<doc["elapsed_s"]
    assert len(doc["results"])==4*n
    sources=set()
    inputs=set()
    packed=[]
    counts=Counter()
    for j,x in enumerate(doc["results"]):
        i=j//4
        length=CONTEXTS[(i+(0,1,3,2)[j%4])%4]
        blocks=length//C
        assert x["index"]==i and x["ctx"]==length
        assert x["domain"] in DOMAINS and x["source"] in known
        assert known[x["source"]]==x["domain"]
        if j%4==0:
            current=x["source"]
            assert current not in sources
            sources.add(current)
            required=(x["required"],x["source_tokens"])
            counts[x["domain"]]+=1
            if x["domain"]=="lookup":
                assert required==(8,0)
            else:
                assert required[0] in ((1,) if x["domain"]=="squad" else (3,5,10))
                assert 0<required[1]<8192
        assert current==x["source"] and required==(x["required"],x["source_tokens"])
        h=x["input"]
        assert len(h)==64 and h not in inputs and (h==current)==(length==32768)
        assert all(c in "0123456789abcdef" for c in h+x["output_hash"]) and len(x["output_hash"])==64
        inputs.add(h)
        if tag in IO_MODES:
            assert x["input_moves"]==move_counts(tag,blocks)
        else:
            assert "input_moves" not in x
        assert x["route"]==("candidate" if custom else "official")
        assert x["forced"]==0 and x["graphs"]==127 and x["request_ticks"]==blocks+127
        assert len(x["events_ms"])==blocks+1
        times=[x[k] for k in METRICS]
        assert all(0<t<120 for t in times)
        assert all(math.isfinite(t) and t>0 for t in x["events_ms"])
        assert times[-1]>=sum(times[:2])
        if custom:
            assert x["policy"]==control["rows"][0]["policy"]
            assert x["int8_qk"]==x["bounded"]==blocks*48
            assert x["projection"]==dict.fromkeys(("qkv","o","qscale"),48*blocks)
            assert x["early"]=={str(t):48 for t in CONTEXTS[:2] if t<=length}
            if "direct_sample" in control["rows"][0]:
                assert x["direct_sample"]==x["early"]
            late=[str(t) for t in CONTEXTS[2:] if t<=length]
            assert x["calls"]==dict.fromkeys(late,96)
            assert x["history"]==dict.fromkeys(late,STEM)
            assert x["binaries"]==dict.fromkeys(late,doc["k640"])
            assert len(x["repairs"])==blocks and all(0<=y<=48 for y in x["repairs"])
        q=x["score"]
        metric=q["fields" if x["domain"]=="lookup" else "token_f1"]
        assert type(q["correct"]) is bool and 0<=metric<=1 and 0<=q["response_tokens"]<=128
        packed.append([int(q["correct"]),metric,q["response_tokens"],x["output_hash"],*times,x.get("repairs",[])])
    assert counts==dict(hotpot=n//2,squad=n//4,lookup=n//4)
    assert sum(r[6] for r in packed)<=doc["elapsed_s"]+1.
    return packed


def summary(metadata,values):
    out={}
    for n in CONTEXTS:
        ids=[i for i,r in enumerate(metadata) if r[3]==n]
        items=[values[i] for i in ids]
        groups={}
        for d in DOMAINS:
            w=[values[i] for i in ids if metadata[i][1]==d]
            groups[d]=dict(size=len(w),hit=sum(x[0] for x in w),metric=mean(x[1] for x in w))
        avg=[mean(x[j] for x in items) for j in (4,5,6)]
        out[str(n)]=dict(n=len(items),domains=groups,
            macro=mean(g["hit"]/g["size"] for g in groups.values()),hits=sum(r[0] for r in items),
            seconds=avg,median=[median(x[j] for x in items) for j in (4,5,6)],
            p95=sorted(x[6] for x in items)[math.ceil(.95*len(items))-1])
    return out


def paired(metadata,values,base,n,repeats=10000):
    import numpy as np
    # Keep task pairs together, use separate strata for the three domains.
    # Within-domain document clustering can make these question intervals
    # optimistic. This is a paired screen, not a task-accuracy certification.
    rng=np.random.default_rng(24627+n)
    sums=np.zeros((repeats,3),dtype=np.float64)
    counts=Counter()
    for d in DOMAINS:
        idx=[i for i,r in enumerate(metadata) if r[3]==n and r[1]==d]
        metrics=[]
        for i in idx:
            u,v=values[i],base[i]
            counts[u[0]-v[0]]+=1
            metrics.append((u[0]-v[0],v[6],u[6]))
        a=np.array(metrics)
        pick=rng.integers(len(a),size=(repeats,len(a)))
        t=a[pick].sum(1)
        sums[:,0]+=t[:,0]/(len(a)*len(DOMAINS))
        sums[:,1:]+=t[:,1:]
    return dict(gains=counts[1],losses=counts[-1],
        delta_macro=np.quantile(sums[:,0],[.025,.975]).tolist(),
        speedup=np.quantile(sums[:,1]/sums[:,2],[.025,.975]).tolist())


def calculate(meta,measure):
    perf={k:summary(meta,d["samples"]) for k,d in measure.items()}
    for tag,stats in perf.items():
        for n,row in stats.items():
            for ref in FPS:
                if ref==tag or ref not in measure:
                    continue
                row["vs_"+ref]=[a/b for a,b in zip(perf[ref][n]["seconds"],row["seconds"])]
            if tag not in FPS:
                row["paired"]={r:paired(meta,measure[tag]["samples"],measure[r]["samples"],int(n))
                           for r in FPS if r in measure}
    return perf


def export(arms,archive,reference=BASE/"prefix_lengths.json"):
    control=json.loads(reference.read_bytes())["raw"]
    previous=json.loads((BASE/"stage_ledger.json").read_bytes())["observations"]
    known={r["meta"]["input_hash"]:r["meta"]["domain"] for r in previous}
    meta=None
    measure={}
    for key,path in arms.items():
        data=path.read_bytes()
        doc=json.loads(data)
        rows=canonical(doc,key,control[key],known)
        idx=row_ids(doc["results"])
        if meta is None:
            meta=idx
        assert idx==meta
        measure[key]=dict(samples=rows,sha256=sha256(data).hexdigest(),
             **{k:doc[k] for k in ("elapsed_s","preheat_s","warmups")})
    perf=calculate(meta,measure)
    out=dict(meta=meta,measure=measure,results=perf)
    for name,stats in perf.items():
        for n,x in stats.items():
            print(name,n,x["hits"],round(x["macro"]*100,2),[round(t,5) for t in x["seconds"]])
    archive.write_bytes((json.dumps(out,separators=(",",":"),allow_nan=False)+"\n").encode())


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("out",type=Path)
    parser.add_argument("inputs",nargs="+")
    parser.add_argument("--fixed",type=Path,default=BASE/"prefix_lengths.json")
    opt=parser.parse_args()
    assert __debug__
    export({k:Path(p) for k,p in (s.split("=",1) for s in opt.inputs)},opt.out,opt.fixed)
