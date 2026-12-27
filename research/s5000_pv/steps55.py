"""Per-step diagnostic for the frozen W8A8 / R44 comparison. Exclude from timing."""
import argparse
from collections import Counter
import csv
import gzip
import datetime
import json
from pathlib import Path
import numpy as np
from audit import read


def load_monitor(base):
    path=Path(base)
    spec=json.loads(path.with_suffix(".json").read_bytes())
    file=path.with_suffix(".csv")
    with (file.open() if file.exists() else gzip.open(path.with_suffix(".csv.gz"),"rt")) as f:
        rows=list(csv.reader(f,skipinitialspace=True))
    fields=("GpuId","Temp","Power","Freq","SlowdownCnt","TotalSlowdownTimeMs","Time")
    assert tuple(rows[0])==fields
    zone=datetime.timezone(datetime.timedelta(seconds=spec["utc_offset_seconds"]))
    data=[]
    for row in rows[1:]:
        if row==rows[0]:
            continue
        assert len(row)==len(fields) and row[0]==spec["gpu"]
        t=datetime.datetime.strptime(row[-1],"%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=zone)
        data.append([t.timestamp(),*list(map(float,row[1:6]))])
    m=np.array(data)
    assert np.all(np.diff(m[:,0])>0) and np.median(np.diff(m[:,0]))<.3
    return spec,m


def attach(base,paths):
    spec,trace=load_monitor(base)
    samples=[]
    for f in paths:
        h,rs=read(f)
        assert h["step_audit"] and str(h["gpu"])==spec["gpu"]
        for x in rs:
            p=x["worker"]["step_times"]
            start=p["first_ts"]
            dt=trace[:,0]-start
            g=(dt>.06)&(dt<p["total_ms"]*.001-.06)
            # Last second of Prefill; exclude 60 ms on both sides of the boundary.
            pre=(dt>=-1.06)&(dt<-.06)
            assert g.sum()>=3 and pre.sum()>=3
            samples.append(dict(arm=x["mode"],i=x["index"],decode=trace[g,1:4].mean(0).tolist(),
                                pre=trace[pre,1:4].mean(0).tolist(),n=int(g.sum())))
    return dict(gpu=spec["gpu"],loop=spec["loop_ms"],thermal_count=int(np.ptp(trace[:,4])),
                thermal_ms=float(np.ptp(trace[:,5])),samples=samples)


def process(paths,telemetry):
    p=Path(__file__).with_name("request_ids.txt").read_text().splitlines()
    metrics={(x["arm"],x["i"]):x for x in telemetry["samples"]}
    def group(path,role):
        h,r=read(path)
        assert h["step_audit"] and str(h["gpu"])==telemetry["gpu"]
        assert [x["index"] for x in r]==list(range(len(r)))
        assert [x["input_hash"] for x in r]==p[:len(r)]
        assert all(x["mode"]==role for x in r)
        x=[v["worker"]["step_times"] for v in r]
        numbers=Counter(i for step in x for i in step["graph_index"])
        assert len(numbers)==1 and list(numbers.values())==[127*len(r)]
        times=np.array([v["replay_ms"] for v in x])
        gaps=np.array([v["gap_ms"] for v in x])
        total=np.array([v["total_ms"] for v in x])
        assert gaps.shape==(len(r),126) and times.shape==(len(r),127)
        assert np.abs(times.sum(1)+gaps.sum(1)-total).max()<.5
        items=dict(first=times[:,0],next15=times[:,1:16].sum(1),
                   middle=times[:,16:96].sum(1),last31=times[:,96:].sum(1),
                   replay=times.sum(1),gaps=gaps.sum(1),span=total,
                   decode=np.array([v["decode_s"]*1e3 for v in r]))
        for name in ("pre","decode"):
            for j,measure in enumerate(("deg_c","watts","mhz")):
                items[name+"_"+measure]=np.array([metrics[(role,i)][name][j] for i in range(len(r))])
        return items,numbers,r
    out,n1,x=group(paths[0],"candidate")
    base,n2,y=group(paths[1],"frozen")
    assert n1==n2 and len(x)==len(y) and len(x)%2==0
    for i,(a,b) in enumerate(zip(x,y)):
        assert (a["pair_position"],b["pair_position"])==(i%2,1-i%2)
    n=len(x)
    draws=np.random.default_rng(55).integers(n//2,size=(20000,n//2))
    result=dict(diagnostic=True,n=n,board=telemetry["gpu"],graph_replays_per_arm=127*n,
                graph_objects=len(n1),thermal_count=telemetry["thermal_count"],
                thermal_ms=telemetry["thermal_ms"],stats={})
    for name,t in out.items():
        u=base[name]
        delta=t-u
        boot=delta.reshape(-1,2).mean(1)[draws].mean(1)
        result["stats"][name]=dict(candidate=float(t.mean()),frozen=float(u.mean()),
                 diff=float(delta.mean()),ci=np.quantile(boot,[.025,.975]).tolist())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("candidate",type=Path)
    p.add_argument("frozen",type=Path)
    p.add_argument("monitor_base",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    paths=args.candidate,args.frozen
    data=attach(args.monitor_base,paths)
    out=process(paths,data)
    out["telemetry"]=data
    args.out.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    for name,d in out["stats"].items():
        print(name,round(d["diff"],5),*[round(v,5) for v in d["ci"]])
