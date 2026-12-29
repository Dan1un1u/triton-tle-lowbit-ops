"""M192. Paired effects in milliseconds. Prompts, not graph captures, are samples."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean
import sys

from ffn_factorial import order,PRES


def summarize(data,repeat=4096):
    assert data["diagnostic"] and data["verified"] and data["matched"]==len(data["rows"])==128
    assert data["probed"]==3 and list(data["regimes"])==["product","prior","prior","product"]
    rows=data["rows"]
    times=("prefill_s","decode_s","wall_s")
    groups=["prior","product"]
    for offset in (0,8):
        seq=[order(i) for i in range(offset,offset+8)]
        assert all(set(x)==set(range(8)) for x in zip(*seq))
        assert Counter((a,b) for x in seq for a,b in zip(x,x[1:]))==Counter(
            (a,b) for a in range(8) for b in range(8) if a!=b)
    for n,r in enumerate(rows):
        i=n//8
        cell=order(i)[n%8]
        assert (r["prompt"],r["cell"],r["arm"],r["slot"],r["replays"])==(i,cell,PRES[cell//4],cell%4+1,127)
        assert all(0<r[t]<60 for t in times)
        assert r["wall_s"]>=max(r[t] for t in times[:2])
    result=dict(prompts=16,matched=128,diagnostic=True,probes=data["probed"],op=data["op_sha256"],
                top8=data["top8"],graph_id=data["graph_id"],paired_unit="prompt",
                positive="faster; interaction is added gain of product when Top8 active",metrics_ms={})
    rng=Random(192)
    samples=[[rng.randrange(16) for _ in range(16)] for _ in range(repeat)]
    def interval(x):
        boots=sorted(fmean(x[i] for i in s) for s in samples)
        return dict(mean=fmean(x),CI95=[boots[repeat//40],boots[-1-repeat//40]],wins=sum(v>0 for v in x))
    for t in times:
        cell=[[next(r[t] for r in rows if r["cell"]==c and r["prompt"]==i)*1000 for i in range(16)]
              for c in range(8)]
        vals={f"{name}_{g}":[fmean(row) for row in zip(*(cell[a*4+s] for s,k in
                    enumerate(data["regimes"]) if k==g))] for a,name in enumerate(("u1","top8")) for g in groups}
        a,b,c,d=vals.values()
        def subtract(x,y):
            return [v-w for v,w in zip(x,y)]
        result["metrics_ms"][t[:-2]]=dict(
            cells={k:fmean(v) for k,v in vals.items()},by_capture=[fmean(v) for v in cell],
            top8_given_prior=interval(subtract(a,c)),top8_given_product=interval(subtract(b,d)),
            product_given_u1=interval(subtract(a,b)),product_given_top8=interval(subtract(c,d)),
            total=interval(subtract(a,d)),interaction=interval(subtract(subtract(c,d),subtract(a,b))))
    return result


def check(job):
    plan=json.loads((job/"ffn-plan.json").read_bytes())
    receipt=json.loads((job/"ffn-receipt.json").read_bytes())
    assert receipt["sha256"]==sha256((job/"requests.json").read_bytes()).hexdigest()
    data=json.loads((job/"ffn-factor.json").read_bytes())
    report=json.loads((job/"requests.json").read_bytes())
    assert report["complete"] and report["natural"] and len(report["samples"])==32
    assert report["ffn_graphs"]["id"]==data["graph_id"] and report["ffn_graphs"]["capture_slots"]==list(range(5))
    assert plan["factorial_product"] and plan["audit_dev"] and plan["packed_decode"]==164
    assert not plan.get("panel") and plan["arms"]==["s296",PRES[0]]
    p=plan["proof"]
    assert data["op_sha256"]==p["sha256"] and data["top8"]==p["libraries"]["ffn_top8"]
    assert p["binaries"][PRES[0]]==p["binaries"][PRES[1]]
    return dict(source=plan["study"]["source"],request_receipt=receipt["sha256"],**summarize(data))


if __name__=="__main__":
    src,target=map(Path,sys.argv[1:])
    value=check(src)
    target.write_text(json.dumps(value,indent=2)+"\n")
