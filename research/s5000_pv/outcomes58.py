"""Post-hoc retrieval breakdown; no model selection or independence claim.

Rows in the layer scan and the natural runs have the same prompts, but
represent separate executions. Never equate their individual hidden states.
Exact testing of a single paired binary outcome is conditional on disagreement.
"""
import json
import math
from pathlib import Path

import numpy as np

from audit import read
from layer_audit import records
from retrieval57 import PIN, verify
from score57 import TEMPLATES


def exact(n,m):
    total=n+m
    return min(1.,2.*sum(math.comb(total,k) for k in range(min(n,m)+1))/2**total)


def describe(items):
    wins=sum(x["diff"]>0 for x in items)
    losses=sum(x["diff"]<0 for x in items)
    def mean(seq):
        return float(np.mean(seq)) if seq else None
    def errors(test):
        pairs=[x for x in items if test(x)]
        return dict(n=len(pairs),mean_relative_l2=mean([x["l2"] for x in pairs]),
                    mean_worst=mean([x["peak"] for x in pairs]))
    return dict(n=len(items),frozen_exact=sum(x["frozen"] for x in items),
                candidate_exact=sum(x["candidate"] for x in items),
                frozen_fields=sum(x["frozen_fields"] for x in items),
                candidate_fields=sum(x["candidate_fields"] for x in items),
                wins=wins,losses=losses,discordant_exact_p=exact(wins,losses),
                all=errors(lambda x:True),lost=errors(lambda x:x["diff"]<0),
                won=errors(lambda x:x["diff"]>0),unchanged=errors(lambda x:x["diff"]==0))


def analyze(folder):
    code={v:k for k,v in verify(PIN.read_text().splitlines()).items()}
    output={}
    all_rows=[]
    for group,ref,cand,files in [
            ("primary","fr31","stage44",("audit44","rest44")),
            ("supplement","xfrozen44","xcand44",("xscan44",))]:
        def load(tag):
            return [x for x in read(folder/(tag+".jsonl.gz"))[1] if x["domain"]=="lookup"]
        old={r["input_hash"]:r for r in load(ref)}
        cur={r["input_hash"]:r for r in load(cand)}
        scans={r["input_hash"]:r for tag in files for r in load(tag)}
        assert old.keys()==cur.keys()==scans.keys() and len(cur)==96
        rows=[]
        for k in old:
            f=old[k]
            g=cur[k]
            assert f["index"]==g["index"]==scans[k]["index"]
            data=records([scans[k]])
            assert len(data)==192
            l2=math.sqrt(math.fsum(x["err"] for x in data)/math.fsum(x["norm"] for x in data))
            rows.append(dict(idx=code[k],template=code[k]%3,index=f["index"],l2=l2,
                peak=max(x["l2"] for x in data),candidate=int(g["correct"]),frozen=int(f["correct"]),
                diff=int(g["correct"])-int(f["correct"]),candidate_fields=round(8*g["fields"]),
                frozen_fields=round(8*f["fields"])))
        by_type={k:describe([x for x in rows if x["template"]==j]) for j,k in enumerate(TEMPLATES)}
        assert all(x["n"]==32 for x in by_type.values())
        output[group]=dict(total=describe(rows),by_template=by_type,rows=rows)
        all_rows+=rows
    assert sorted(x["idx"] for x in all_rows)==list(range(280,472))
    return output


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    out=analyze(Path(__file__).resolve().parent/"evidence")
    args.out.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    for g,record in out.items():
        print(g,record["total"])
