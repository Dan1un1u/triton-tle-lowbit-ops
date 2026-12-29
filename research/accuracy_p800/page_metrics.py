"""Separate prefill, accumulated Decode drift and single-call physical permutation effects."""
import argparse
from pathlib import Path

import torch
from trajectory import read, open_trace, logit_comparison, save, relative


def aggregate(rows):
    result = {}
    for section in ("changed","fixed_weight"):
        for field in rows[0][section]:
            vals=[r[section][field] for r in rows]
            d=torch.tensor([v["relative"] for v in vals],dtype=torch.float64)
            result[section+"/"+field]=dict(calls=len(vals),
                    differing_calls=sum(v["number"]>0 for v in vals),
                    coordinates=sum(v["number"] for v in vals),
                    p95=float(d.quantile(.95)),worst=float(d.max()),
                    peak=max(v["peak"] for v in vals))
    return result


def difference(a,b):
    A,B=map(open_trace,(a/"decode.pt",b/"decode.pt"))
    assert set(A)==set(B)
    fields=("q_code","q_scale","context","o_code","o_scale")
    result={}
    for step in (1,19):
        output={}
        for j,name in enumerate(fields):
            x,y= [torch.stack([part[step,i][j].view(-1) for i in range(48)]) for part in (A,B)]
            ids=(x!=y).any(1).nonzero().flatten().tolist()
            output[name]=dict(first=ids[0] if ids else None,layers=len(ids),relative=relative(x,y))
        result[step]=output
    return result


def compare(ref,second,natural):
    p,q=[read(t/"results/study.json") for t in (ref,second)]
    teacher=read(natural/"results/study.json")
    assert p["device_uuid"]==q["device_uuid"]==teacher["device_uuid"]
    assert all(t["page_probe"] and t["completed"] and t["teacher_forced"] for t in (p,q))
    assert not p["rotated"] and q["rotated"] and p["source"]==q["source"]==p["arm"]==q["arm"]
    data={(r["case"],r["phase"]):r for r in teacher["samples"] if r["arm"]==p["source"]}
    pooled=[]
    summary={}
    for x in p["observations"]:
        i=x["case"]
        original=data[i,"main"]
        y,=[r for r in q["observations"] if r["case"]==i]
        assert x["page"]==original["page"]!=y["page"]
        assert x["teacher_digest"]==y["teacher_digest"] and x["request"]==y["request"]
        a,b=[trial/"trace-private"/str(i) for trial in (ref,second)]
        left,right=[open_trace(root/"observations.pt") for root in (a,b)]
        logs=logit_comparison(left,right,original["score"]["response_tokens"])
        ix=logs["first"]["index"] if logs["first"] else 128
        if (i,"rotate") in data:
            natural_row=data[i,"rotate"]
            assert natural_row["page"]==y["page"]
            assert right["picked"].tolist()[:ix+1]==natural_row["ids"][:ix+1]
        prefill={key:sum(not torch.equal(obs[key],right["rows"][loc][key])
                     for loc,obs in left["rows"].items())
                 for key in ("query","key","value","context","output_proj","router","ids","mlp_out")}
        interventions=read(a/"page-effects.json")+read(b/"page-effects.json")
        summary[i]=dict(logits=logs,prefill_changed_blocks=prefill,
                        graph=difference(a,b),operator=aggregate(interventions))
        pooled.extend(interventions)
        print(i,"first",ix,"prefill",prefill["context"],flush=True)
        del left,right
    return dict(aggregated=aggregate(pooled),cases=summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("out","source","left","right"):
        p.add_argument(field,type=Path)
    a=p.parse_args()
    save(a.out,compare(a.left,a.right,a.source))
