"""Clustered sensitivity analysis of the four matched context-length cohorts.

Preserve the same question across all arms and lengths, and group questions
sharing a 32-token prefix at any required passage start. Passage prefixes are
an overlap proxy, not proof of independence. Export group sizes and numerical
records only. This script does not alter model input, task membership or scores.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from prefix_inputs import MANIFEST, read, CONTEXTS
from score_panel import DOMAINS


def components(meta, folder, width=32):
    # Clustering is deterministic and never inspects a model answer.
    assert width>0
    rows={r[2]:r[1] for r in meta}
    assert len(rows)*4==len(meta)
    manifest=read(folder/"manifest.json",MANIFEST)
    bundles={}
    passage_count=Counter()
    overlap=Counter()
    for d in DOMAINS:
        keys=sorted(k for k,t in rows.items() if t==d)
        parent={k:k for k in keys}
        def root(k):
            while k!=parent[k]:
                parent[k]=parent[parent[k]]
                k=parent[k]
            return k
        prefix={}
        seen=set()
        if d!="lookup":
            for block in ([8,9,10] if d=="hotpot" else [0,1]):
                b=manifest["batches"][block]
                assert Path(b["file"]).name==b["file"]
                for r in read(folder/b["file"],b["sha256"]):
                    key=r["request_sha256"]
                    if key not in parent:
                        continue
                    assert key not in seen and r["domain"]==d
                    seen.add(key)
                    for offset in r["starts"]:
                        passage_count[d]+=1
                        key_prefix=tuple(r["input"][offset:offset+width])
                        assert len(key_prefix)==width
                        if key_prefix in prefix:
                            other=prefix[key_prefix]
                            overlap[d]+=1
                            parent[root(key)]=root(other)
                        else:
                            prefix[key_prefix]=key
            assert seen==set(keys)
        groups={}
        for k in keys:
            groups.setdefault(root(k),[]).append(k)
        bundles[d]=list(groups.values())
    return dict(width=width,count=dict(passage_count),shared=dict(overlap),bundles=bundles)


def draws(meta,proposed,reference,groups,ns=10000,seed=7684):
    # Three performance columns plus one hit/miss indicator per length.
    assert len(proposed)==len(reference)==len(meta)
    index={(x[2],x[3]):j for j,x in enumerate(meta)}
    assert len(index)==len(meta)
    rng=np.random.default_rng(seed)
    macro=np.zeros((ns,4),np.float64)
    times=np.zeros((ns,4,2,3),np.float64)
    for d in DOMAINS:
        a=[]
        for group in groups[d]:
            stats=np.zeros((4,8),np.float64)
            for key in group:
                for i,n in enumerate(CONTEXTS):
                    j=index[key,n]
                    assert meta[j][1]==d
                    x,y=proposed[j],reference[j]
                    stats[i]+=np.array([1,x[0]-y[0],*x[4:7],*y[4:7]])
            a.append(stats)
        m=len(a)
        block=np.asarray(a)
        assert block.shape==(m,4,8) and m>0
        for j in range(0,ns,128):
            take=rng.integers(m,size=(min(ns-j,128),m))
            t=block[take].sum(axis=1)
            macro[j:j+len(t)]+=t[:,:,1]/t[:,:,0]/len(DOMAINS)
            times[j:j+len(t)]+=t[:,:,2:].reshape(-1,4,2,3)
    speed=times[:,:,1,:]/times[:,:,0,:]
    def ci(x,alpha=.05):
        return np.quantile(x,[alpha/2,1-alpha/2],axis=0).T.tolist()
    # Four separate intervals with a simple multiplicity correction per metric.
    return dict(delta95=ci(macro),delta_family95=ci(macro,.05/4),
                speed95=[ci(speed[:,:,i]) for i in range(3)],wall_family95=ci(speed[:,:,2],.05/4),
                across_delta95=ci(macro.mean(axis=1)),
                across_speed95=ci(times[:,:,1,:].sum(axis=1)/times[:,:,0,:].sum(axis=1)))


def analyze(ledger,cluster):
    meta=ledger["meta"]
    assert len(meta)==4*384
    for d,groups in cluster["bundles"].items():
        keys=[k for g in groups for k in g]
        assert len(set(keys))==len(keys) and set(keys)=={x[2] for x in meta if x[1]==d}
    measures=ledger["measure"]
    obs={}
    for name,c in measures.items():
        timing=c["samples"]
        total=sum(x[6] for x in timing)
        row=dict(count=len(timing),preheat=c["preheat_s"],batch=c["elapsed_s"],
                 requests=total,overhead=c["elapsed_s"]-total,
                 by_length=[sum(r[6] for r,k in zip(timing,meta) if k[3]==n) for n in CONTEXTS])
        if name not in ("bf16","w8a8"):
            row["paired"]={ref:draws(meta,timing,measures[ref]["samples"],cluster["bundles"])
                           for ref in ("bf16","w8a8")}
        obs[name]=row
    return dict(by_arm=obs,draws=10000,unit="question or required-prefix cluster",
                clusters={d:dict(Counter(map(len,groups))) for d,groups in cluster["bundles"].items()},
                lengths=CONTEXTS,seconds=["prefill","decode","request"])


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("ledger",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--inputs",type=Path,help="path to private fresh1/inputs")
    opt=parser.parse_args()
    assert __debug__
    ledger=json.loads(opt.ledger.read_bytes())
    if opt.inputs is None:
        old=json.loads(opt.output.read_bytes())
        groups=old["groups"]
        new=analyze(ledger,groups)
        assert json.loads(json.dumps(new))==old["analysis"]
        print("Verified grouped intervals on",len(ledger["meta"])//4,"questions")
    else:
        groups=components(ledger["meta"],opt.inputs)
        stats=analyze(ledger,groups)
        opt.output.write_bytes((json.dumps(dict(groups=groups,analysis=stats),allow_nan=False,
            separators=(",",":"))+"\n").encode())
        print(stats["clusters"])
