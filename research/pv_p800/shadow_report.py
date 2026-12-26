"""Offline report for the independent FP-PV counterfactual, never for speed."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean

from evidence import read, natural, verify_options, validate_history, percentile, dispatch_sample


def evaluate(path,timed=None,partial=False):
    base=read(path)
    board=verify_options(base)
    assert base["arm"]=="portable" and base["untimed_pv_shadow"]
    rows=base["samples"]
    rec=[json.loads(s) for s in path.with_suffix(".shadow.jsonl").read_text().splitlines()]
    assert len(rows)==len(rec)
    if not partial:
        assert len(rows)==384 and [divmod(i,64) for i in range(384)]==[(s["shard"],s["index"]) for s in rows]
    digest=rec[0]["binary"]
    route=dispatch_sample(rows[0])
    assert route and route["policy"]
    panels=[]
    for i,(s,r) in enumerate(zip(rows,rec)):
        validate_history(s,digest)
        assert dispatch_sample(s)==route
        assert s["qk_calls"]==192 and s["graph_replays"]==127
        assert all(s[k]==r[k] for k in ("input_hash","shard","index","domain"))
        assert s["output_token_sha256"]==r["token_hash"]
        assert r["binary"]==digest and len(r["rows"])==96
        assert r["total_extra"]==(i+1)*192 and r["additional_launches"]==192
        for idx,(diff,energy,n,m,changed,zero) in enumerate(r["rows"]):
            assert math.isfinite(diff+energy) and energy>0 and diff>=0
            assert changed or n==m
            assert (not zero) or (not changed and not diff)
            assert 0<=n<=2048 and 0<=m<=2048
            panels.append((i,idx,s["domain"],diff,energy,n,m,changed,zero))
    def group(items):
        assert items
        e=[math.sqrt(t[3]/t[4]) for t in items]
        worst=items[e.index(max(e))]
        return dict(rows=len(items),worst_at=[worst[0],worst[1]+96],
            max_l2=max(e),pooled_l2=math.sqrt(sum(t[3] for t in items)/sum(t[4] for t in items)),
            mean_l2=mean(e),p95_l2=percentile(e,.95),p99_l2=percentile(e,.99),
            over_budget=sum(v>=.01 for v in e),
            requests_above=len(set(t[0] for t,v in zip(items,e) if v>=.01)),
            mixed_repairs=sum(t[5] for t in items),float_repairs=sum(t[6] for t in items),
            different_plans=sum(t[7] for t in items),fixed_zero=sum(t[8] for t in items))
    report=dict(untimed=True,source=sha256(path.read_bytes()).hexdigest(),
        raw=sha256(path.with_suffix(".shadow.jsonl").read_bytes()).hexdigest(),
        board=board,requests=len(rows),binary=digest,policy=route["policy"],
        all=group(panels),nonzero_budgets=group([r for r in panels if not r[8]]),
        by_task={task:group([t for t in panels if t[2]==task]) for task in sorted({t[2] for t in panels})},
        by_context={8192*(3+i):group([t for t in panels if t[1]//48==i]) for i in range(2)},
        by_slot={i+96:group([t for t in panels if t[1]==i]) for i in range(96)})
    # Publish sufficient statistics to verify the pooled and worst errors
    # without releasing any positions of queries, token IDs or tensor values.
    report["ordered_inputs"]=sha256("".join(s["input_hash"] for s in rows).encode()).hexdigest()
    report["per_request"]=[]
    report["different_repairs"]=[]
    for i in range(len(rows)):
        sample=panels[96*i:96*(i+1)]
        assert all(z[0]==i for z in sample)
        worst=max(sample,key=lambda z:z[3]/z[4])
        report["per_request"].append(dict(sse=sum(z[3] for z in sample),power=sum(z[4] for z in sample),
            max_l2=math.sqrt(worst[3]/worst[4]),slot=worst[1]+96,
            above=sum(z[3]>=.0001*z[4] for z in sample)))
        report["different_repairs"].extend([dict(request=i,slot=z[1]+96,mixed=z[5],floating=z[6],
            l2=math.sqrt(z[3]/z[4])) for z in sample if z[7]])
    if timed:
        assert not partial
        perf,clean=natural(timed)
        assert perf["k640"]==digest and perf["pv_dispatch"]==route
        assert [s["input_hash"] for s in rows]==[v["input_hash"] for v in clean]
        out={x["input_hash"]:x["output_token_sha256"] for x in clean}
        assert len(out)==len(rec)
        report["timed_source"]=perf["source"]
        report["identical_output_digests"]=sum(out[r["input_hash"]]==r["token_hash"] for r in rec)
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--timed",type=Path)
    ap.add_argument("--partial",action="store_true")
    args=ap.parse_args()
    r=evaluate(args.path,args.timed,args.partial)
    args.out.write_text(json.dumps(r,indent=2,allow_nan=False)+"\n")
    print(r["requests"],r["all"])
