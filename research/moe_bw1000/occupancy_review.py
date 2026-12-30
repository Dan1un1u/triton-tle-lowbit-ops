"""Check the JIT launch ABI experiment against the fixed M235 machine programs."""
from pathlib import Path
import argparse
import json
from summary import timing,summarize


def review(job,source):
    def read(p):return json.loads(p.read_bytes())
    x=read(job/"ffn-occupancy.json")
    plan=read(job/"ffn-plan.json")
    a=read(source/"ffn-lab.json")
    assert a["verified"] and x["verified"] and x["stage"]=="M246"
    assert all(a[k]==x[k] for k in ("bus","ref","index"))
    assert plan["study"]["source"]==x["study"] and plan["study"]["verified"]
    assert plan["overlay"]==x["contracts"] and x["ref"]==plan["ref"]["source"]
    assert x["binaries"]["joint"]==a["norm"]["rowparity"]
    for name in ("gate","down","encode","post"):
        assert x["binaries"][name]==a["binaries"]["p_duet"]["rms" if name=="post" else name]
    modes=["normal","four","three","two"]
    assert modes==x["variants"]
    out={k:x[k] for k in ("bus","study","index","ref","stage","limits","binaries","isa")}
    out["timing"]={}
    for which in ("encode","post","joint","from_topk"):
        records=[v for v in x["tests"] if which in v]
        assert [v["site"]for v in records]==([0,60,120] if which=="joint" else [0,60,120,191])
        trial=[]
        for v in records:
            assert v["exact"] and v[which]["graph_batch"]==3
            assert set(v["checks"])==set(modes)
            assert all(r["exact"] and r["ok"] and r["output_l2"]<.01 for r in v["checks"].values())
            t=timing(v[which])
            assert list(t)==modes and all(len(times)==x["rounds"]>=21 for times in t.values())
            trial.append(t)
        out["timing"][which]=summarize(trial)
        if which=="from_topk":continue
        assert x["isa"][which]["sha256"]==x["binaries"][which]["sha256"]
        for k,limit in zip(modes,(40,16,12,8)):
            v=x["limits"][which][k]
            assert 0<v["waves_per_cu"]==4*v["blocks_per_cu"]<=limit
    out["worst_l2"]=max(r["output_l2"] for z in x["tests"] for r in z["checks"].values())
    out["exact"]=True
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("job","source","output"):parser.add_argument(k,type=Path)
    args=parser.parse_args()
    result=review(args.job,args.source)
    with args.output.open("x") as f:json.dump(result,f,allow_nan=False)
