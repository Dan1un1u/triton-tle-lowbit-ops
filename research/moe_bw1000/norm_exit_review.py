"""Bind row-encoding trials to the real S296 captures and M235 reference."""
import argparse
from pathlib import Path
import json
from summary import timing,summarize


def review(job,source):
    def read(p):return json.loads(p.read_bytes())
    x=read(job/"ffn-norm-exit.json")
    plan=read(job/"ffn-plan.json")
    a=read(source/"ffn-lab.json")
    assert a["verified"] and x["verified"] and x["stage"]=="M242" and x["same_pointers"]
    assert all(a[k]==x[k] for k in ("bus","ref","index"))
    assert plan["study"]["source"]==x["study"] and plan["study"]["verified"]
    assert plan["overlay"]==x["contracts"] and x["ref"]==plan["ref"]["source"]
    assert x["binaries"]["joint_original"]==a["norm"]["rowparity"]
    assert x["binaries"]["post_original"]==a["binaries"]["p_duet"]["rms"]
    assert set(x["grid"])=={"1","2"} and x["grid"]["1"]["mismatch"]==0
    assert all(r["tested"]==32640*2048 for r in x["grid"].values())
    modes=["original","bounds"]+([] if x["grid"]["2"]["mismatch"] else ["single"])
    out={k:x[k] for k in ("stage","diagnostic","verified","ref","index","study","bus","rounds",
                              "same_pointers","isa","binaries","grid")}
    out["timing"]={}
    for which in ("post","joint"):
        records=[v for v in x["tests"] if which in v]
        assert [v["site"]for v in records]==([0,60,120,191] if which=="post" else [0,60,120])
        trial=[]
        for v in records:
            assert v["exact"] and v[which]["graph_batch"]==3
            t=timing(v[which])
            assert list(t)==modes and all(len(times)==x["rounds"]>=21 for times in t.values())
            trial.append(t)
        out["timing"][which]=summarize(trial)
        for k in modes:
            name=which+"_"+k
            assert x["isa"][name]["sha256"]==x["binaries"][name]["sha256"]
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("job","source","output"):parser.add_argument(k,type=Path)
    args=parser.parse_args()
    result=review(args.job,args.source)
    with args.output.open("x") as f:json.dump(result,f,allow_nan=False)
