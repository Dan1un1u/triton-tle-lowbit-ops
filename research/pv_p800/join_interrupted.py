"""Produce a separately labelled shard restart ledger after an interrupted run.

Never change the original reports. Keep only complete shards. A partially
written shard is re-run in full, and its overlap is audited, not used twice.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from evidence import read, verify_options, natural, validate_history


def join(initial, restart, output, reason):
    assert not output.exists()
    a,b=read(initial),read(restart)
    assert not a["completed"] and b["completed"]
    assert not a.get("captured") and not b.get("captured") and not a.get("probe") and not b.get("probe")
    left,right=a["samples"],b["samples"]
    start=(len(left)//64)*64
    assert 0<start<384 and len(right)==384-start
    for key in ("arm","vllm","input_tokens","output_tokens","effective_graph_mode",
                "device_uuid","options","method","natural"):
        assert a[key]==b[key],key
    assert verify_options({**a,"completed":True})==verify_options(b)
    for i,row in enumerate(left):
        assert (row["shard"],row["index"])==divmod(i,64)
    if a["arm"]=="portable":
        expected=left[0]["long_history_sha256"]["32768"]
        for row in left+right:
            validate_history(row,expected)
            assert row["graph_replays"]==127 and row["qk_calls"]==192
    overlap=list(zip(left[start:],right))
    assert all(x["input_hash"]==y["input_hash"] and x["domain"]==y["domain"] for x,y in overlap)
    audit=dict(source_sha256=[sha256(p.read_bytes()).hexdigest() for p in (initial,restart)],
            reason=reason,first_completed=False,observed_before_interrupt=len(left),
            retained_first=start,retained_restart=len(right),overlap_discarded=len(overlap),
            same_output=sum(x["output_token_sha256"]==y["output_token_sha256"] for x,y in overlap),
            same_score=sum(x["score"]==y["score"] for x,y in overlap),
            restart_warmup=b["warmup"],single_process=False)
    output.write_text(json.dumps({**a,"samples":left[:start]+right,"completed":True,
                    "restart_record":audit},allow_nan=False))
    natural(output)
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("initial",type=Path)
    p.add_argument("restart",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--reason",required=True)
    cfg=p.parse_args()
    join(cfg.initial,cfg.restart,cfg.output,cfg.reason)
