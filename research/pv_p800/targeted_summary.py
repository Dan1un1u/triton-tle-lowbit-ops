"""Report risk density, blocking, bitset selection, packing and wall time separately."""
from argparse import ArgumentParser
import json
from hashlib import sha256
from math import sqrt
from pathlib import Path
from statistics import median


def collect(folder):
    reports={}
    hashes=set()
    board=set()
    def read(name):
        raw=(folder/name).read_bytes()
        x=json.loads(raw)
        reports[name]=sha256(raw).hexdigest()
        assert x["policy"]==29
        hashes.add(x["binary"])
        board.add(x["board"])
        return x["rows"]
    old=read("massCap/stages1.json")
    new=read("massCap/stageng.json")
    assert old.keys()==new.keys()
    effects={}
    for k,r in old.items():
        a=new[k]
        for field in ("n","lanes","rows"):
            assert a[field]==r[field]
        effects[k]=dict(rows=r["rows"],tiles=r["n"],lanes=r["lanes"])
        for lab,c in (("generic",r),("raw",a)):
            assert c["other_unchanged"]
            effects[k][lab]={key:b["ms"] for key,b in c["times"].items()}
    outcome={}
    for name in ("memo","bilingual","citations"):
        risk=read("massCap/shift-"+name+".json")
        micro=read("massCap/sparse-"+name+".json")
        host=read("targetA/wall-"+name+".json")
        assert risk.keys()==micro.keys()==host.keys()==set(map(str,range(144,192)))
        zero=[r["0"] for r in risk.values()]
        hist={shift:sum(r[shift]["n"] for r in risk.values()) for shift in risk["144"]}
        stats={field:sum(r[field] for r in zero) for field in ("high","low","invalid","nonfinite","unique","n","small","half")}
        stats["materialized"]=stats["n"]*128
        stats["amplification"]=stats["materialized"]/stats["unique"]
        assert stats["high"]==stats["unique"]
        assert not stats["low"] and not stats["invalid"] and not stats["nonfinite"]
        rows={}
        ticks={}
        for idx,r in host.items():
            s=micro[idx]
            ref=risk[idx]["0"]
            assert s["n"]==r["n"]==ref["n"] and bool(r["eligible"])==(r["n"]>=8)
            if not r["eligible"]:
                continue
            assert s["rows"]==r["rows"]==ref["unique"]
            assert bool(r["converted"])==(s["lanes"]<=min(32,s["n"]//2))
            assert r["repeat_exact"] and r["same_ids"]
            assert all(len(t)==9 and min(t)>0 for t in r["wall_ms"].values())
            times={a:median(vals) for a,vals in r["wall_ms"].items()}
            m=rows[idx]=dict(windows=r["n"],rows=r["rows"],select=r["converted"],host_ms=times,
                             lanes=s["lanes"],saved_ms=times["full"]-times["targeted"])
            for key in ("protected_l2","delta"):
                e,n=r[key]
                m[key]=sqrt(e/n)
            if r["converted"]:
                assert r["converted"]==r["rows"] and s["other_unchanged"]
                m["graph_ms"]={k:t["ms"] for k,t in s["times"].items()}
        all_items=list(rows.values())
        converted=[v for v in all_items if v["select"]]
        totals=dict(eligible=len(all_items),applied=len(converted),
                    windows=sum(v["windows"] for v in converted),rows=sum(v["select"] for v in converted),
                    wins=sum(v["saved_ms"]>0 for v in all_items))
        for lab,scope in (("full",all_items),("targeted",all_items)):
            totals[lab+"_host_ms"]=sum(v["host_ms"][lab] for v in scope)
        for lab in ("dense","compact"):
            totals[lab+"_graph_ms"]=sum(v["graph_ms"][lab] for v in converted)
        for key in ("protected_l2","delta"):
            totals[key]=max(v[key] for v in converted)
        totals["saved_ms"]=sum(v["saved_ms"] for v in all_items)
        outcome[name]=dict(signal=stats,origins=hist,replay=totals,rows=rows)
    assert len(hashes)==len(board)==1
    return dict(board=board.pop(),binary=hashes.pop(),inputs=reports,components=effects,domains=outcome,
                boundary="Repair only. Graph is the device replay on selected layers. Wall includes row membership, metadata, sync and any rejected plans on all eligible layers; initial tile flag readback is common.")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    opt=p.parse_args()
    report=collect(opt.root)
    opt.out.write_bytes((json.dumps(report,allow_nan=False,indent=2)+"\n").encode())
    for c,r in report["domains"].items():
        print(c,r["replay"])
