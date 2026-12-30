"""Reject capacity claims unless both the image and all three data pointers are fixed."""
import argparse
import json
from pathlib import Path
from summary import extract, summarize, timing


def review(job,reference):
    p=job/"ffn-depth.json"
    src=json.loads(p.read_bytes())
    plan=json.loads((job/"ffn-plan.json").read_bytes())
    base=json.loads((reference/"ffn-step.json").read_bytes())
    assert src["stage"]=="M236" and src["verified"] and src["diagnostic"]
    assert plan["task"]=="lab" and plan["study"]["verified"] and src["study"]==plan["study"]["source"]
    assert src["contracts"]==plan["overlay"] and src["ref"]==plan["ref"]["source"]
    assert base["verified"] and base["stage"]=="M222" and base["arithmetic"]["differences"]==0
    assert all(src[k]==base[k] for k in ("ref","index","bus"))
    assert src["shared_addresses"] and src["unguarded"]==["biased"]
    keys,lim=src["axes"]
    assert keys==["encode","biased","guarded"] and lim==[64,8192,9216,10240,12288,16384,20480,32768]
    for k in keys:
        for field in ("text","binaries"):
            assert src[field][k]==base[field][k]
        info=src["isa"][k]
        caps=src["ceilings"][k]
        active=[caps[str(i)]["blocks"] for i in lim]
        assert active==sorted(active,reverse=True) and active[0]==info["limit"]["blocks_per_cu"]
        assert active[-1]==2 and active[4]==5 and info["waves"]==4
        assert all(caps[str(i)]["waves"]==4*q for i,q in zip(lim,active))
    assert [r["site"] for r in src["tests"]]==[0,60,120,191]
    for row in src["tests"]:
        assert row["below_range"]==0 and row["timed_output_exact"] and row["encode"]["graph_batch"]==3
        rec=timing(row["encode"])
        assert set(rec)=={f"{k}_{i}" for k in keys for i in lim}
        assert all(len(a)==src["rounds"]>=21 for a in rec.values())
    out=extract(p)
    out.update({k:src[k] for k in ("stage","axes","text","ceilings","shared_addresses","unguarded")})
    out["within_program"]={k:summarize([{str(i):r["encode"]["samples_us"][f"{k}_{i}"] for i in lim}
                                         for r in src["tests"]]) for k in keys}
    out["checked"]=True
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("job","reference","output"):parser.add_argument(k,type=Path)
    args=parser.parse_args()
    result=review(args.job,args.reference)
    with args.output.open("x") as f:json.dump(result,f,allow_nan=False)
    for k,t in result["within_program"].items():
        print(k,[round(v["mean_of_medians_us"],2) for v in t["entries"].values()])
