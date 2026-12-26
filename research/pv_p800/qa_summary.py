"""Join the three full PyTorch audits to the independent timed QA results."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from evidence import verify_options, validate_history, natural, dispatch_sample, read

TASKS = {"hotpot","squad","lookup"}


def validate(path,binary,board):
    raw=read(path)
    assert verify_options(raw)==board and raw["untimed_qa_check"]
    assert raw["natural"] and raw["arm"]=="portable"
    items=raw["qa_check"]
    assert len(items)==3 and {x["domain"] for x in items}==TASKS
    target=dispatch_sample(items[0])
    for record in items:
        assert record["qk_calls"]==192 and record["graph_replays"]==127
        assert record["shard"]==0 and dispatch_sample(record)==target
        validate_history(record,binary)
    return items


def summarize(root,timed):
    meta=read(root/"untimed.json")
    raw=root/"run"/"results"/"spot.json"
    items=validate(raw,meta["binary"],meta["board"])
    proof,data=natural(timed)
    assert proof["k640"]==meta["binary"]
    report=dict(untimed=True,board=meta["board"],binary=meta["binary"],timed_source=proof["source"],
                source=sha256(raw.read_bytes()).hexdigest(),results={})
    for rec in items:
        domain=rec["domain"]
        first=next(x for x in data if x["domain"]==domain)
        assert all(rec[k]==first[k] for k in ("domain","shard","index","input_hash"))
        assert proof["pv_dispatch"]==dispatch_sample(rec)
        trace=root/("qa-"+domain+".json")
        audit=read(trace)
        assert audit["series"]==domain and set(map(int,audit["rows"]))==set(range(192))
        assert audit["k640"]==proof["k640"] and (audit["first"],audit["last"])==(0,192)
        assert all(0<=r["l2"]<=r["max_head_l2"]<.01 and r["checked_values"]==33554432
                   for r in audit["rows"].values())
        assert sum(b["checked"] for b in audit["blocks"].values())==192*33554432
        report["results"][domain]=dict(index=first["index"],input_hash=first["input_hash"],
            same_output=rec["output_token_sha256"]==first["output_token_sha256"],
            source=sha256(trace.read_bytes()).hexdigest(),blocks=audit["blocks"],
            plan=audit["plan"],early=audit["early"],
            max_head_pv=max(max(r["algorithm_head_l2"]) for i,r in audit["rows"].items() if int(i)>=96))
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("timed",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    result=summarize(args.root,args.timed)
    args.output.write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
