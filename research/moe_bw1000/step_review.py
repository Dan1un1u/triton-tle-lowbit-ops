"""Audit the M222 stored-step experiment, without importing Triton."""
import argparse
import json
from pathlib import Path
import ffn_step_proof as proof
from ffn_issue_live import TWO_SLOT
from summary import extract


def summarize(job,reference):
    p=job/"ffn-step.json"
    data=json.loads(p.read_bytes())
    plan=json.loads((job/"ffn-plan.json").read_bytes())
    base=json.loads((reference/"ffn-lab.json").read_bytes())
    assert data["diagnostic"] and data["verified"] and data["stage"]=="M222"
    assert plan["task"]=="lab" and plan["study"]["verified"] and data["study"]==plan["study"]["source"]
    assert data["contracts"]==plan["overlay"] and data["ref"]==plan["ref"]["source"]==base["ref"]
    assert all(data[k]==base[k] for k in ("bus","index"))
    assert data["text"]["gate"]==TWO_SLOT
    for k in ("gate","down","encode"):
        assert data["binaries"][k]==base["binaries"]["p_issue"][k]
    req=data["arithmetic"]
    assert all(req[k]==v for k,v in proof.prove().items())
    assert req["signed_pairs"]==2*1153*128*(proof.HI-proof.LO)
    assert req["differences"]==0 and req["guard_fallback_ctas"]==2048
    x,y=req["factor_interval"]
    assert -1/proof.MARGIN < x < 0 < y < 1/proof.MARGIN
    assert data["variants"]==["issue","biased","guarded","dense","both"]
    assert data["unguarded"]==["biased","both"]
    assert [r["site"] for r in data["tests"]]==[0,60,120,191]
    for row in data["tests"]:
        assert row["timed_output_exact"] and row["below_range"]==0
        assert set(row["checks"])==set(data["variants"])
        for v in row["checks"].values():
            assert v["exact"] and v["ok"] and v["output_l2"]<.01
        for k in ("encode","from_topk"):
            stats=row[k]
            assert stats["graph_replay_verified"] and stats["graph_batch"]==3
            assert stats["samples_us"].keys()==row["checks"].keys()
    out=extract(p)
    out.update({k:data[k] for k in ("arithmetic","isa","text","stage","variants","unguarded")})
    out["control_checked"]=True
    for r in data["tests"]:
        out["site_checks"][str(r["site"])].update({k:r[k] for k in ("zero_rows","below_range")})
    return out


if __name__=="__main__":
    a=argparse.ArgumentParser()
    for opt in ("job","reference","output"):
        a.add_argument(opt,type=Path)
    args=a.parse_args()
    result=summarize(args.job,args.reference)
    with args.output.open("x") as f:json.dump(result,f,allow_nan=False)
    for k,v in result["timing"].items():
        print(k,{n:round(t["mean_of_medians_us"],2) for n,t in v["entries"].items()})
