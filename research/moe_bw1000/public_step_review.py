"""Validate the external FP16 round trip and separate it from W8 model data."""
import argparse
from pathlib import Path
import json
import summary
from ffn_half_proof import certificate


def main(job,baseline):
    raw=job/"ffn-lab.json"
    base=json.loads((baseline/"ffn-lab.json").read_bytes())
    data=json.loads(raw.read_bytes())
    plan=json.loads((job/"ffn-plan.json").read_bytes())
    assert plan["task"]=="lab" and plan["study"]["verified"] and data["study"]==plan["study"]["source"]
    assert data["ref"]==plan["ref"]["source"]==base["ref"]
    assert all(data[k]==base[k] for k in ("index","bus"))
    assert len(data["tests"])==4 and len({r["site"] for r in data["tests"]})==4
    result=summary.extract(raw)
    result["public_step"]=[]
    blocks=[]
    for row in data["tests"]:
        assert row["timed_output_exact"]
        v=row["vendor"]["public_step"]
        d=v["domain"]
        assert d["math"]==certificate() and d["mismatch"]==0 and d["measured"]["positive"]==31743
        assert v["bitwise"] and v["bytes"]==288*1024**2
        samples=summary.timing(v["timing"])
        assert next(iter(samples))=="vendor" and set(samples)==set(v["l2"])
        for k,err in v["l2"].items():
            if k!="vendor":
                assert err<.01 and not v["code"][k]["spills"]
        blocks.append(samples)
        result["public_step"].append({k:y for k,y in v.items() if k!="timing"})
    result["matched"]={}
    result["public_time"]=summary.summarize(blocks)
    for k in blocks[0]:
        if k.startswith("old_"):
            new=k.replace("old_","shared_")
            result["matched"][k]=summary.summarize([{k:b[k],new:b[new]} for b in blocks])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("job","reference","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    r=main(args.job,args.reference)
    with args.out.open("x") as f: json.dump(r,f,allow_nan=False)
