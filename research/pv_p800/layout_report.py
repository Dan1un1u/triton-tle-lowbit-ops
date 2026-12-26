"""Test whether generation variability coincides with the natural page allocator.

All page IDs, logits and token values remain private. Match orders by their
hashes, not by request number, so a changed allocator cannot pass by accident.
This diagnostic includes tensor copies. Its times are never reported.
"""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median

from evidence import read, validate_history, verify_options, dispatch_sample
from window_pressure import BINARY
from stage_results import write
from write_repeat import expected_inputs

ROOT=Path(__file__).resolve().parent/"evidence"


def analyze(path):
    x=read(path)
    board=verify_options(x)
    assert x["completed"] and x["natural"] and x["arm"]=="portable"
    assert x["repeat_without_switch"]==8 and x["untimed_layout_audit"]
    rows=x["samples"]
    assert len(rows) in (192,768)
    n=len(rows)//8
    inputs=expected_inputs(read(ROOT/"stage_ledger.json"),n//6)
    groups=[]
    for i,meta in enumerate(inputs):
        runs=[]
        for j,y in enumerate(rows[8*i:8*i+8]):
            assert y["graph_replays"]==127 and y["qk_calls"]==192
            validate_history(y,BINARY)
            policy=dispatch_sample(y)
            assert policy["policy"]==29 and policy["targeted"]==8 and policy["bind_rows"]==1
            assert all(y[k]==v for k,v in meta.items())
            assert len(y["same_graded_ids"])==len(y["common_prefix"])==j
            used=y["score"]["response_tokens"]
            for same,prefix,prev in zip(y["same_graded_ids"],y["common_prefix"],runs):
                assert (prefix>0)==(y["first_token_hash"]==prev["first"])
                assert (prefix==128)==(y["output_token_sha256"]==prev["tokens"])
                assert same==(prev["length"]==used and prefix>=used)
            runs.append(dict(pages=y["page_order"],first=y["first_token_hash"],logits=y["full_logits"],
                        tokens=y["output_token_sha256"],length=used,prefix=y["common_prefix"],
                        correct=y["score"]["correct"],counts=y["prefill_repair_copy"]["windows"]))
        groups.append(dict(meta=meta,runs=runs))
    return dict(source=sha256(path.read_bytes()).hexdigest(),board=board,
                binary=BINARY,records=groups,summary=compute(groups))


def compute(groups):
    sets={"same":[],"different":[]}
    pages=Counter()
    counts=[]
    for entry in groups:
        seq=entry["runs"]
        assert len(seq)==8
        pages[len(set(x["pages"] for x in seq))]+=1
        row=Counter()
        for i,s in enumerate(seq):
            assert all(len(s[k])==64 for k in ("pages","logits","first","tokens"))
            assert len(s["prefix"])==i and 0<=s["length"]<=128
            for j,t in enumerate(seq[:i]):
                length=s["prefix"][j]
                assert 0<=length<=128 and (length==128)==(t["tokens"]==s["tokens"])
                assert (length>0)==(t["first"]==s["first"])
                label="same" if t["pages"]==s["pages"] else "different"
                row[label]+=1
                graded=length>=s["length"]==t["length"]
                pair=dict(first=length>0,all_tokens=length==128,graded=graded,
                    exact=s["correct"]==t["correct"],logits=s["logits"]==t["logits"],
                    repairs=s["counts"]==t["counts"])
                assert not pair["graded"] or pair["exact"]
                sets[label].append((pair,length,i-j))
        assert row["same"]+row["different"]==28
        counts.append(bool(row["same"] and row["different"]))
    summary={}
    for name,pairs in sets.items():
        item=dict(pairs=len(pairs),lags={str(k):v for k,v in sorted(Counter(z[2] for z in pairs).items())})
        if pairs:
            lengths=[p for _,p,_ in pairs if p<128]
            item["matches"]={k:sum(int(r[k]) for r,_,_ in pairs) for k in pairs[0][0]}
            item["median_prefix_if_different"]=median(lengths) if lengths else None
            item["shortest_prefix"]=min(p for _,p,_ in pairs)
        summary[name]=item
    return dict(requests=len(groups),both_comparisons=sum(counts),
                unique_orders={str(k):v for k,v in pages.items()},strata=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    d=analyze(args.raw)
    print(d["summary"])
    write(args.out,d)
