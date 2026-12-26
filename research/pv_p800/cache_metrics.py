"""XProfiler trace reduction for HBM counters.

The device emits sparse C samples. Preserve raw sums, durations, zero counts,
and per-bin extrema. Require a known traffic control before inferring units.
Only hold 1D summary arrays in memory. No trace strings are exported.
"""
from argparse import ArgumentParser
from bisect import bisect_right
from hashlib import sha256
import json
from mmap import mmap, ACCESS_READ
from pathlib import Path
import re

MARK = re.compile(rb'"ts":([0-9.eE+-]+),"dur":([0-9.eE+-]+),"ph":"X","pid":\d+,"tid":"?\d+"?,"name":"(PV_(?:CAL|K640)_BW_[0-9A-Za-z_]+)"')
POINT = re.compile(rb'"args":\{"Cache(Rd|Wr)ThroughputHbm":"([0-9.eE+-]+)"\},"cat":"Cache(?:Rd|Wr)ThroughputHbm","ts":([0-9.eE+-]+),"dur":([0-9.eE+-]+)')


def empty():
    return dict(n=0, nonzero=0, raw=0., area=0., minimum=None, maximum=None,
                first_us=None, last_us=None, sample_duration_sum=0., bins=[0.]*10)


def extract(raw):
    marks=sorted((float(m[1]),float(m[2]),m[3].decode()) for m in MARK.finditer(raw))
    assert marks and len({k for a,d,k in marks})==len(marks)
    for (a,d,k),(b,_,_) in zip(marks,marks[1:]):
        assert d>0 and a+d<b
    starts=[a for a,d,k in marks]
    reports={k:dict(duration_us=d,Rd=empty(),Wr=empty()) for a,d,k in marks}
    counts=dict(Rd=0,Wr=0)
    keys={b"Rd":"Rd",b"Wr":"Wr"}
    for obj in POINT.finditer(raw):
        key=keys[obj[1]]
        counts[key]+=1
        t=float(obj[3])
        i=bisect_right(starts,t)-1
        if i<0:
            continue
        a,d,k=marks[i]
        if t>=a+d:
            continue
        v=float(obj[2])
        span=float(obj[4])
        r=reports[k][key]
        r["n"]+=1
        r["nonzero"]+=int(v>0.)
        r["raw"]+=v
        r["area"]+=v*span
        r["sample_duration_sum"]+=span
        r["bins"][min(int((t-a)/d*10),9)]+=v*span
        if r["first_us"] is None:
            r.update(first_us=t-a,last_us=t-a,minimum=v,maximum=v)
        else:
            r.update(first_us=min(t-a,r["first_us"]),last_us=max(t-a,r["last_us"]),
                     minimum=min(v,r["minimum"]),maximum=max(v,r["maximum"]))
    for key in keys.values():
        assert counts[key]==len(re.findall(b'"cat":"Cache'+key.encode()+b'ThroughputHbm"',raw)),key
    return dict(trace=sha256(raw).hexdigest(),samples=counts,marks=reports)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("trace",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    with a.trace.open("rb") as f, mmap(f.fileno(),0,access=ACCESS_READ) as raw:
        result=extract(raw)
    a.out.write_bytes((json.dumps(result,allow_nan=False)+"\n").encode())
    for key,row in result["marks"].items():
        print(key,round(row["duration_us"],1),
              *[(x["n"],round(x["area"],3),x["maximum"])
                for x in (row["Rd"],row["Wr"])])


if __name__=="__main__":
    main()
