"""Distinguish serial service time, per-wave overlap, and end-to-end changes.

Use the layout of named lab runs (see EXPERIMENTS.md). No activations or
machine credentials are required for this reducer. Sum only nonoverlapping
whole invocations, never individual hardware counters.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean,median


def slim(d):
    return {k:v["ms"] for k,v in d.items()}


def retire(g):
    src=g("return13/test/retire")
    rows=src["rows"]
    assert set(map(int,rows))==set(range(96,192))
    names=tuple(src["binaries"])
    assert len(set(src["binaries"].values()))==len(names)
    for r in rows.values():
        assert r["exact_before_after"]
        assert set(r["timing"])==set(names)
        assert all(len(x["samples_ms"])==9 and median(x["samples_ms"])==x["ms"]
                   for x in r["timing"].values())
    def reduce(group):
        totals={n:sum(r["timing"][n]["ms"] for r in group) for n in names}
        savings={}
        for n in names[1:]:
            diff=[(r["timing"]["pinned"]["ms"]-r["timing"][n]["ms"])*1000 for r in group]
            savings[n]=dict(faster=sum(x>0 for x in diff),total_ms=sum(diff)/1000,
                            median_us=median(diff),worst_us=min(diff))
        return dict(n=len(group),time_ms=totals,savings=savings)
    out={k:src[k] for k in ("board","binaries")}
    for lo,tag in ((96,"24K"),(144,"32K")):
        block=[rows[str(i)] for i in range(lo,lo+48)]
        active=[r for r in block if any(r["control"])]
        zeros=[r for r in block if not any(r["control"])]
        out[tag]=dict(all=reduce(block),nonzero_budget=reduce(active),disabled=reduce(zeros))
    out["calls"]={k:dict(verified=r["exact_before_after"],panels=sum(r["control"]),
                    repairs=r["repairs"],ms=slim(r["timing"])) for k,r in rows.items()}
    return out


def collect(root):
    files={}
    def g(name):
        path=root/(name+".json")
        files[name]=sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_bytes())
    retirements=retire(g)
    sha=retirements["binaries"]["pinned"]
    asm=g("credit13/assembly")["main"]
    assert asm["binary_sha"]==sha and asm["exact_xpubin_rebuild"]
    info={k:v for k,v in asm.items() if k not in ("example","disassembler")}
    for tag in ("out-credit","live-credit"):
        for r in g("credit13/"+tag)["rows"].values():
            assert r["source"]==sha and len(r["bitwise_checked"])==5
    signals={}
    for tag in ("out-credit","live-credit"):
        x=g("credit13/"+tag)
        for idx,r in x["rows"].items():
            signals[idx]=dict(board=x["board"],instrumented=r["instrumented"],
                      control_ms=r["timing"]["control"]["ms"],
                      bitwise=r["bitwise_checked"],delta_us=r["added_us"])
    waves={}
    stages=g("credit13/roles-fenced")
    for idx,r in stages.items():
        assert r["hashes"]["production"]==sha and all(r["equal"].values())
        trace=g("credit13/waves-"+idx)
        job=g("credit13/k640-waves-"+idx)
        assert job["sha256"]==sha
        waves[idx]={}
        for kind,z in trace.items():
            item=z["traced_units"]["0"]
            data=job["waves"][kind]
            assert item["rounds"]==z["launches"]==12 and len(data["samples_ms"])==5
            waves[idx][kind]=dict(events_median_ms=data["median_ms"],unit0=item["medians"],
                                  traced_launches=item["rounds"],event_samples=len(data["samples_ms"]),jobs=len(data["jobs"]))
    balance=g("edge13/wave_balance")
    assert balance["binary"]==sha
    splits={}
    for tag,s in (("24K",96),("32K",144)):
        calls=[c for k,c in balance["items"].items() if s<=int(k)<s+48]
        for c in calls:
            assert all(all(e["same"].values()) and sum(e["launches"])==288
                       for e in c["checks"].values())
        splits[tag]=dict(calls=len(calls),split_ms={
            name:mean(c["timing"][name]["ms"] for c in calls) for name in calls[0]["timing"]})
    phases=g("edge13/phases")
    direct=g("edge13/epilogue")
    drain=g("edge13/drain")
    assert phases["binary"]==drain["binary"]==sha and phases["board"]==direct["board"]
    for name,d in direct["contexts"].items():
        assert d["checked"]==8192*32*128 and all(d["equal_on_finite"].values())
        d["ms"]=slim(d["ms"])
        assert phases["contexts"][name]["equal"]
    for name,d in drain["contexts"].items():
        assert not d["contract"]["0"]["finite_differences"]
        d["ms"]=slim(d["ms"])
    return dict(inputs=files,k640=sha,compiler=info,waves=waves,roles=stages,delays=signals,
                split=splits,phases=phases,direct=direct,layout_diagnostic=drain,
                return_credit=retirements)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    out=collect(a.root)
    a.out.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    for k in ("24K","32K"):
        print(k,out["return_credit"][k]["all"])
