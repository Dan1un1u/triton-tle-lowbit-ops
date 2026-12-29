"""Check gross clock or temperature shifts during paired natural requests.

Device readings are samples, not per-kernel counters. Do not correct timings.
The host clock bracket includes the audit overhead. The first and last token
intervals are used as durations only, never subtracted from wall timestamps.
"""
from bisect import bisect_left,bisect_right
from collections import defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
from statistics import median
from device_stats import stats


def interior(a,b,p,d,trim):
    # s, the actual scheduled instant, lies between a and b-p-d.
    # Intersect all feasible [s,s+p] and all feasible [s+p,s+p+d].
    assert p>0 and d>0 and b-a>=p+d and trim>=0
    return ((b-p-d+trim,a+p-trim),(b-d+trim,a+p+d-trim))


def scan(job):
    raw=(job/"requests.json").read_bytes()
    req=json.loads(raw)
    config=json.loads((job/"ffn-plan.json").read_bytes())
    trace=job.with_name(job.name+".device.json").read_bytes()
    t=json.loads(trace)
    assert req["complete"] and config["telemetry"] and config["task"]=="natural" and t["complete"]
    assert req["ffn_proof"]==config["proof"]
    readings=t["samples"]
    times=[row["ns"] for row in readings]
    assert all(a<b for a,b in zip(times,times[1:]))
    assert all(row["audit"]["graph_replays"]==127 for row in req["samples"])
    trim=25_000_000
    bins=defaultdict(lambda:defaultdict(list))
    skew=[]
    last=-1
    for row in req["samples"]:
        a,b=row["ffn_clock"]
        assert last<a<b
        last=b
        p,d=(round(row[k]*1e9) for k in ("prefill_s","decode_s"))
        skew.append((b-a-p-d)/1e6)
        complete=interior(a,b,p,d,trim)
        for name,(lo,hi) in zip(("prefill","decode"),complete,strict=True):
            left=bisect_left(times,lo)
            right=bisect_right(times,hi)
            bins[row["arm"]][name].append(readings[left:right])
    results={}
    for arm,sections in bins.items():
        results[arm]={}
        for name,windows in sections.items():
            values=[r for w in windows for r in w]
            assert values and len(windows)==384
            results[arm][name]=dict(measured=sum(bool(w) for w in windows),readings=len(values),
                                     observed=stats(values,t["fields"]))
    assert len(bins)==(1 if config["standalone"] else 2)
    return dict(arm=results,period_s=t["period"],source=sha256(raw).hexdigest(),
                trace=sha256(trace).hexdigest(),study=config["study"]["source"],
                padding_ms=trim/1e6,envelope_slack_ms=[min(skew),median(skew),max(skew)])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks must be enabled")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("runs",type=Path,nargs="+")
    a=parser.parse_args()
    values={p.name:scan(p) for p in a.runs}
    assert len(values)==len(a.runs)
    with a.output.open("x") as f:json.dump(values,f,allow_nan=False)
