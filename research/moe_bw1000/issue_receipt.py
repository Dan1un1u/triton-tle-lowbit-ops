"""Check the actual loaded code separately from per-request launch counts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from ffn_compiler_ab import code_hash
from ffn_issue_live import validate as validate_gate, IMAGE as GATE
from ffn_duet_live import validate as validate_down, IMAGE as DOWN

ISSUED=("p_issue+cross","p_duet+cross")


def checked_metadata(record):
    assert record["spills"]==0
    assert 0<=record["assemble_s"] and 0<=record["load_s"]
    return {n:v for n,v in record.items() if n not in ("assemble_s","load_s")}


def verify_loaded(job,plan):
    lab=plan["task"]=="lab"
    if lab:
        entry=json.loads((job/"ffn-lab.json").read_bytes())
        assert entry["verified"] and entry["study"]==plan["study"]["source"]
        assert entry["contracts"]==plan["overlay"]
        bins=entry["binaries"]
        arm=entry["arms"][-1]+"+cross"
    else:
        entry=plan
        bins={k.removesuffix("+cross"):v for k,v in plan["proof"]["binaries"].items()}
        arm=plan["arms"][-1]
        assert plan["arms"]==([arm] if plan["standalone"] else ["s296",arm])
    assert arm in ISSUED and (arm==ISSUED[1])==("down_issue" in entry)
    info={}
    for component,image,receipt,fn in (
        ("gate",GATE,"ffn-issue-loaded.json",validate_gate),
        ("down",DOWN,"ffn-down-loaded.json",validate_down)):
        if component=="down" and arm==ISSUED[0]:
            assert not (job/image).exists() and not (job/receipt).exists()
            continue
        record=json.loads((job/receipt).read_bytes())
        info[component]=checked_metadata(record)
        assert info[component]==checked_metadata(entry[component+"_issue"])
        raw=(job/image).read_bytes()
        assert record["after"]==sha256(raw).hexdigest()==bins[arm.removesuffix("+cross")][component]["sha256"]
        assert record["code"]==code_hash(raw)
        fn(record,bins)
    return info


def ledger(job):
    def read(n):
        return json.loads((job/n).read_bytes())
    p=read("ffn-plan.json")
    assert p["study"]["verified"] and not p["study"]["extra_files"]
    assert p["task"] in ("lab","fixed","natural")
    receipt=verify_loaded(job,p)
    count={}
    filename="ffn-lab.json"
    if p["task"]=="lab":
        from ffn_budget import lab_request
        resource=lab_request(read(filename))
    else:
        resource=p["proof"].get("wave_budget")
    if p["task"]!="lab":
        filename="requests.json"
        response=read(filename)
        assert read("ffn-receipt.json")==dict(complete=True,sha256=sha256((job/filename).read_bytes()).hexdigest())
        assert response["arms"]==p["arms"] and response["complete"]
        arm=response["arms"][-1]
        for r in response["samples"]:
            if r["arm"]==arm:
                assert r["ffn"]["calls"]==192 and r["ffn"]["binaries"]==p["proof"]["binaries"][arm]
                from ffn_budget import require
                require(p["proof"],r["ffn"])
            else:
                assert r["arm"]=="s296" and "ffn" not in r
            assert r["audit"]["graph_replays"]==127 and r["audit"]["pv"]["calls"]==192
            count[r["arm"]]=count.get(r["arm"],0)+1
        assert set(count)==set(response["arms"]) and len(set(count.values()))==1
    result=dict(components=receipt,counts=count,source=p["study"]["source"],
                evidence=sha256((job/filename).read_bytes()).hexdigest(),task=p["task"],
                standalone=p["standalone"],value_audit=bool(p.get("value_audit")),
                serving=bool(p.get("issue_serving")))
    if resource is not None:
        result["wave_budget"]=resource
    return result


def chart(paths):
    data={}
    for job in paths:
        record=ledger(job)
        assert job.name not in data
        if data:
            first=next(iter(data.values()))
            for key in ("source","components"):
                assert record[key]==first[key]
        data[job.name]=record
    assert data
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("jobs",nargs="+",type=Path)
    args=p.parse_args()
    data=chart(args.jobs)
    with args.out.open("x") as f: json.dump(data,f,allow_nan=False)
