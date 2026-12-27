"""Validate the Moore Perf Compute replay, export the numeric evidence only."""
import argparse
import ast
import json
from pathlib import Path
import re
import sqlite3
import statistics as stat


def parse(p,db,pci):
    lines=p.read_text().splitlines()
    assert not any("==ERROR==" in x or "No kernels were profiled" in x for x in lines)
    passes={int(x) for x in re.findall(r'Application replay pass (\d+)',p.read_text())}
    assert passes and sum('exit code(0)' in row for row in lines)==len(passes)
    db=sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)
    info,=db.execute("select * from profile_info").fetchone()
    assert pci.encode() in info
    by_mode={}
    ids={}
    for line in lines:
        if line.startswith("identity "):
            _,mode,row=line.split(" ",2)
            obj=ast.literal_eval(row)
            assert obj==ids.setdefault(mode,obj)
        tag=re.match(r"^\s+\d+ - (?:void mutlass::)?(\w+).*?, Context \d+, Stream \d+, Device 0",line)
        if tag:
            name=tag[1]
            rows=by_mode.setdefault(name,[])
            if name in ("history_q160_cached_anchor","causal_q96_pv_guard") and len(rows)>=5 and "fp16" in ids:
                name+="_fp16"
                rows=by_mode.setdefault(name,[])
            rows.append({})
        m=re.match(r"^\s+(\w+__[\w.]+)\s+.*?([-+]?[.\d]+(?:e[-+]\d+)?)\s*$",line,re.I)
        if m:
            rows[-1][m[1]]=float(m[2])
    assert ids and by_mode
    for name,rows in by_mode.items():
        assert len(rows)==5 and all(row.keys()==rows[0].keys() for row in rows)
        print(name,end=' ')
        for k in ["gpu__time_duration.max","ddr__read_bytes.sum","ddr__write_bytes.sum",
                  "mp__data_bank_conflicts_shared_mem.sum","mp__throughput.avg.pct_of_peak_sustained_elapsed"]:
            if k in rows[0]:
                print(round(stat.median(z[k] for z in rows)* (1 if "pct" in k else 1.e-6),3),end=" ")
        print()
    return dict(pci=pci,case=[47,8192,32768],passes=len(passes),identities=ids,
                raw=by_mode,diagnostic=True,version="1.3.0-85bf41325")


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('report',type=Path)
    p.add_argument('pci')
    p.add_argument('out',type=Path)
    a=p.parse_args()
    result=parse(a.log,a.report.resolve(),a.pci)
    with a.out.open("x") as f:
        json.dump(result,f,allow_nan=False,indent=2)
