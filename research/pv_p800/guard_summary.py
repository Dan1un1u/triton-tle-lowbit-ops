"""Check the four guard readback schedules with paired timings, including final waits."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import math

from evidence import read
from stage_results import write
from window_pressure import BINARY

SLOTS=(0,14,47,48,62,95,96,110,143,144,158,191)
MODES=("late","late_event","early","early_event")


def check(d):
    assert d["binary"]==BINARY and type(d["matrix"]) is bool
    assert tuple(map(int,d["data"]))==SLOTS
    assert d["columns"]==["until_flags","cpu_selection","final_wait","wall"]
    assert d["loops"]>=8 and d["loops"]%4==0
    times={}
    for k,r in d["data"].items():
        assert len(r["source"])==64 and r["tiles"]>=0 and r["checks"]
        assert tuple(r["samples_us"])==MODES
        times[k]={}
        for name,rows in r["samples_us"].items():
            assert len(rows)==d["loops"]
            assert all(len(v)==4 and all(math.isfinite(t) and t>=0 for t in v)
                       and math.isclose(sum(v[:3]),v[3]) and v[3]>0 for v in rows)
            times[k][name]=list(map(median,zip(*rows)))

    def stats(indices):
        def diff(before,after):
            return [times[str(i)][before][3]-times[str(i)][after][3] for i in indices]
        def describe(items):
            return dict(median_us=median(items),min_us=min(items),max_us=max(items),
                        mean_us=sum(items)/len(items),wins=sum(x>0. for x in items))
        gain=diff("late","early_event")
        return dict(n=len(indices),total=describe(gain),
                    earlier_blocking=describe(diff("late","early")),
                    pinned_after=describe(diff("late","late_event")),
                    earlier_pinned=describe(diff("late_event","early_event")),
                    pinned_before=describe(diff("early","early_event")))
    return dict(columns=d["columns"],slot_medians=times,
                by_context={str((i+1)*8192):stats(SLOTS[3*i:3*i+3]) for i in range(4)},
                all=stats(SLOTS))


def summarize(pair):
    assert set(pair)=={"short","matrix"}
    a,b=pair["short"],pair["matrix"]
    assert not a["matrix"] and b["matrix"] and a["board"]==b["board"]
    assert all((a["data"][k]["source"],a["data"][k]["tiles"])==
               (b["data"][k]["source"],b["data"][k]["tiles"]) for k in a["data"])
    return {k:check(v) for k,v in pair.items()}


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    opt=p.parse_args()
    raw={k:read(opt.folder/name) for k,name in (("short","guard-32.json"),("matrix","with-mac.json"))}
    out=summarize(raw)
    write(opt.output,dict(records=raw,summary=out))
    for k,t in out.items():
        print(k, t["all"]["total"])
