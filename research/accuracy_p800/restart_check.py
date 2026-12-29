"""Compare an interrupted prefix against a complete restart. Never combine scores.

Read private study records in place. Publish only counts, never token ids or
device identifiers. Without a complete page log, only stored per-request page
digests are available in the interrupted run.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from export import public


def check(a,b):
    assert not a["completed"] and b["completed"]
    for k in ("config","device_uuid","binaries","graph","vllm","signatures"):
        assert a[k]==b[k],k
    assert 0<len(a["samples"])<len(b["samples"])
    assert a["config"]["panel"]=="diagnostic"
    result={}
    for i,(u,v) in enumerate(zip(a["samples"],b["samples"])):
        x,y=[public(r,b["config"],"restart",i) for r in (u,v)]
        for k in ("input_sha256","case","phase","arm","task","slot","replays"):
            assert x[k]==y[k], (k,i)
        key=x["arm"]
        c=result.setdefault(key,Counter())
        c["n"]+=1
        c["same_page"]+=x["page"]==y["page"]
        c["same_tokens"]+=u["ids"]==v["ids"]
        n=min(128,x["before_eos"]+1,y["before_eos"]+1)
        c["same_until_eos"]+=u["ids"][:n]==v["ids"][:n]
        c["same_correctness"]+=x["correct"]==y["correct"]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("interrupted","complete","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    stats=check(*(json.loads((d/"results/study.json").read_bytes()) for d in (a.interrupted,a.complete)))
    assert not a.out.exists()
    a.out.write_bytes((json.dumps(stats,indent=2)+"\n").encode())
    print(stats)
