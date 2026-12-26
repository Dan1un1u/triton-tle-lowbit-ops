"""Compare all attention outputs on a fixed, stratified subset. No timing or grading."""
import argparse
import math
import json
from collections import Counter
from pathlib import Path


def select_indices(domains):
    assert len(domains)==384
    chosen=[]
    for shard in range(6):
        for domain,n in (("hotpot",4),("squad",2),("lookup",2)):
            pool=[i for i in range(shard*64,(shard+1)*64) if domains[i]==domain]
            assert len(pool)==8*n
            chosen.extend(pool[:n])
    assert len(set(chosen))==48
    return sorted(chosen)


def records(items):
    """Each data point is the full per-layer 8192 x 32 x 128 output."""
    points=[]
    for row in items:
        pv=row["worker"]["pv"]
        seen=set()
        for prefix in ("","fp_"):
            assert set(pv[prefix+"scan"])==set(pv[prefix+"used"])
            for key,values in pv[prefix+"scan"].items():
                layers=pv[prefix+"used"][key]
                assert len(values)==len(layers)
                for layer,(err,norm) in zip(layers,values):
                    assert err>=0 and norm>0 and math.isfinite(err+norm)
                    assert (key,layer) not in seen
                    seen.add((key,layer))
                    points.append(dict(index=row["index"],domain=row["domain"],
                       context=int(key),layer=layer,fp8=not prefix,err=err,norm=norm,
                       l2=math.sqrt(err/norm)))
        assert len(seen)==192
    return points


def summary(points):
    import statistics
    maximum=max(points,key=lambda r:r["l2"])
    vals=sorted(x["l2"] for x in points)
    return dict(n=len(vals),global_l2=math.sqrt(math.fsum(x["err"] for x in points)/
                                              math.fsum(x["norm"] for x in points)),
                median=statistics.median(vals),p95=vals[math.ceil(.95*len(vals))-1],
                peak=maximum,at_least_one_percent=sum(v>=.01 for v in vals))


def exceedances(points):
    outliers=[x for x in points if x["l2"]>=.01]
    return dict(unique_inputs=len({x["index"] for x in outliers}),
                layers=dict(sorted(Counter(str(x["layer"]) for x in outliers).items())),
                contexts=dict(sorted(Counter(str(x["context"]) for x in outliers).items())),
                domains=dict(sorted(Counter(x["domain"] for x in outliers).items())))


def analyze(quick,guarded):
    from audit import read
    ids=Path(__file__).with_name("request_ids.txt").read_text().splitlines()
    head,rows=read(quick)
    other,protected=read(guarded)
    assert head["dispatch"]["pv"]==other["dispatch"]["pv"]
    assert head["gpu"]==other["gpu"]
    assert head["layer_audit"] and other["layer_audit"]
    assert head["indices"]==other["indices"]==[r["index"] for r in rows]
    assert sorted(head["indices"])==head["indices"] and len(set(head["indices"]))==48
    assert len(rows)==len(protected)==48
    for i,(a,b) in enumerate(zip(rows,protected)):
        assert a["index"]==b["index"] and a["domain"]==b["domain"]
        assert a["input_hash"]==b["input_hash"]==ids[a["index"]]
        assert a["pair_position"]==i%2 and b["pair_position"]==1-i%2
    assert Counter(r["domain"] for r in rows)=={"hotpot":24,"squad":12,"lookup":12}
    out=dict(indices=head["indices"],gpu=head["gpu"],same_reference_generations=sum(
        a["output_hash"]==b["output_hash"] for a,b in zip(rows,protected)))
    for key,arm,items in (("pv",head,rows),("guarded",other,protected)):
        points=records(items)
        out[key]=dict(protected=arm["protected"],all=summary(points),
            fp8=summary([p for p in points if p["fp8"]]),
            fp16=summary([p for p in points if not p["fp8"]]),
            exceedances=exceedances(points),
            by_context={str(k):summary([p for p in points if p["context"]==k])
                        for k in (8192,16384,24576,32768)},
            by_domain={d:summary([p for p in points if p["domain"]==d])
                       for d in ("hotpot","squad","lookup")})
    return out


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("guarded",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    result=analyze(args.base,args.guarded)
    args.out.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
    for k in ("pv","guarded"):
        print(k,result[k]["all"])
