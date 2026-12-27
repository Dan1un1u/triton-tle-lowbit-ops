"""Can prompt-level output error identify retrieval failures on unseen reruns?

Descriptive join on prompts, not trajectories. Both experiments used the same
physical board. A scan lets frozen outputs feed the next layer. The scored
candidate runs independently. Estimating these two statistics from ground
truth is not a deployable scheduling rule.
"""
from collections import Counter, defaultdict
from itertools import product
import json
import math
from pathlib import Path

from audit import read
from layer_audit import records
from proof_chain import sha
from retrieval57 import PIN, verify
from score57 import request

DATA=Path(__file__).resolve().parent/"evidence"
BUDGET=8


def joined(root):
    pins={v:k for k,v in verify(PIN.read_text().splitlines()).items()}
    metadata=[]
    scan={}
    for key,low in (("chain44all",280),("chain-extra44",376)):
        proof=json.loads((root/(key+".json")).read_bytes())
        metadata.append(proof)
        count=0
        for name,digest in proof["logs"].items():
            file=root/name
            assert sha(file)==digest
            h,rows=read(file)
            assert h["gpu"]==proof["hardware_card"] and h["layer_audit"]
            for row in rows:
                if row["domain"]!="lookup":
                    continue
                sig=row["input_hash"]
                assert sig not in scan and low<=pins[sig]<low+96
                points=[p for p in records([row]) if p["fp8"]]
                assert len(points)==135
                assert {(p["context"],p["layer"]) for p in points}=={
                    (n,k) for n in (16384,24576,32768) for k in range(48) if k not in (4,14,45)}
                scan[sig]=dict(digest=row["output_hash"],
                    maximum=max(p["l2"] for p in points),
                    pooled=math.sqrt(math.fsum(p["err"] for p in points)/math.fsum(p["norm"] for p in points)))
                count+=1
        assert count==96
    proof=json.loads((root/"ret57.json").read_bytes())["proof"]
    assert all((x["hardware_card"],x["identity"])==(proof["hardware_card"],proof["identity"]) for x in metadata)
    tested={}
    for name,digest in proof["logs"].items():
        file=root/name
        assert sha(file)==digest
        h,rows=read(file)
        assert h["gpu"]==proof["hardware_card"] and h["retrieval57"]=="recheck"
        assert not h["forced_tokens"] and not h["profiler"]
        request("recheck",rows)
        kind,={r["mode"] for r in rows}
        assert kind not in tested
        tested[kind]={r["input_hash"]:r for r in rows}
        assert set(tested[kind])==set(scan)
    assert set(tested)=={"frozen","matched","candidate"} and len(scan)==192
    groups=defaultdict(list)
    for sig,x in scan.items():
        seed=pins[sig]
        pair={k:r[sig] for k,r in tested.items()}
        groups[(int(seed>=376),seed%3)].append(dict(sig=sig,**x,
            scores={k:int(v["correct"]) for k,v in pair.items()},
            fields={k:round(8*v["fields"]) for k,v in pair.items()},
            same_path_tokens=x["digest"]==pair["frozen"]["output_hash"]))
    assert len(groups)==6 and all(len(g)==32 for g in groups.values())
    return proof["hardware_card"],[groups[k] for k in sorted(groups)]


def exact_control(groups,take=BUDGET):
    # Enumerate the random allocation at fixed per-stratum cost, conditioning
    # on observed paired outcomes. Counts are arbitrary precision integers.
    dist=Counter({(0,0):1})
    for g in groups:
        older=sum(x["scores"]["frozen"]>x["scores"]["candidate"] for x in g)
        newer=sum(x["scores"]["frozen"]<x["scores"]["candidate"] for x in g)
        flat=len(g)-older-newer
        fresh=Counter()
        for a,b in product(range(min(take,older)+1),range(min(take,newer)+1)):
            if not 0<=take-a-b<=flat:
                continue
            weight=math.comb(older,a)*math.comb(newer,b)*math.comb(flat,take-a-b)
            for (c,d),n in dist.items():
                fresh[(a+c,b+d)]+=n*weight
        dist=fresh
    total=math.prod(math.comb(len(g),take) for g in groups)
    assert total==sum(dist.values())
    def interval(e):
        vals=Counter()
        for ab,n in dist.items():
            vals[e(*ab)]+=n
        def quantile(r):
            n=0
            for val in sorted(vals):
                n+=vals[val]
                if 40*n>=r*total:
                    return val
        return {"mean":sum(v*n for v,n in vals.items())/total,"central95":[quantile(1),quantile(39)]}
    return {"hits":interval(lambda a,b:a),"net":interval(lambda a,b:a-b)}


def counts(group):
    t=[x["scores"] for x in group]
    up=sum(p["candidate"]>p["frozen"] for p in t)
    down=sum(p["candidate"]<p["frozen"] for p in t)
    return dict(n=len(t),lost=down,gained=up,net_if_frozen=down-up,
        net_if_matched=sum(p["matched"]-p["candidate"] for p in t),
        field_net_if_frozen=sum(x["fields"]["frozen"]-x["fields"]["candidate"] for x in group),
        same_frozen_tokens=sum(x["same_path_tokens"] for x in group))


def analyze(data):
    gpu,groups=joined(data)
    flat=sum(groups,[])
    result=dict(gpu=gpu,group_size=32,take_per_group=BUDGET,
                all=counts(flat),any_above=counts([x for x in flat if x["maximum"]>=.01]),
                random=exact_control(groups))
    for k in ("maximum","pooled"):
        ranked=[sorted(g,key=lambda x:(-x[k],x["sig"])) for g in groups]
        assert all(g[BUDGET-1][k]>g[BUDGET][k] for g in ranked)
        chosen=[x for g in ranked for x in g[:BUDGET]]
        result[k]=dict(top=counts(chosen),
                       primary=counts(chosen[:3*BUDGET]),extra=counts(chosen[3*BUDGET:]),
                       range_percent=[min(x[k] for x in flat)*100,max(x[k] for x in flat)*100])
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    z=analyze(DATA)
    (DATA/"risk81.json").write_bytes((json.dumps(z,indent=2,allow_nan=False)+"\n").encode())
    print(z)
