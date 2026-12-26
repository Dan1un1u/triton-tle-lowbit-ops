"""Shared-input inspection, all output elements. No timed or scored data."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

from audit import read
from layer_audit import summary,exceedances
from protection import select

HERE=Path(__file__).parent
CTX=(8192,16384,24576,32768)
FIELDS=["norm","fp_err","low_err","ref_drift","fp_drift","low_drift","quant_delta","fp_norm"]


def report_points(items):
    return dict(all=summary(items),exceedances=exceedances(items),
        by_context={str(k):summary([p for p in items if p["context"]==k]) for k in CTX},
        by_domain={d:summary([p for p in items if p["domain"]==d])
                    for d in ("hotpot","squad","lookup")})


def differences(points):
    nonzero=[p for p in points if p["err"]>0]
    return dict(n=len(points),different=len(nonzero),
                max_l2=max(p["l2"] for p in points),
                first=nonzero[0] if nonzero else None)


def compare(src):
    head,rows=read(src)
    ids=(HERE/"request_ids.txt").read_text().splitlines()
    mask=select(json.loads((HERE/"evidence"/"mdl17-scan.json").read_bytes()))
    assert head["common_layers"] and head["layer_audit"] and head["protected"]==mask["base"]
    assert Counter(r["domain"] for r in rows)=={"hotpot":24,"squad":12,"lookup":12}
    assert head["indices"]==[r["index"] for r in rows]==sorted(set(head["indices"]))
    assert len(head["indices"])==48 and all(ids[r["index"]]==r["input_hash"] for r in rows)
    policies={"pv":mask["base"],"guarded":mask["protected"]}
    points={k:[] for k in policies}
    incremental={k:[] for k in policies}
    matched=[]
    repeated={k:[] for k in ("frozen","fp16","fp8")}
    for row in rows:
        pv=row["worker"]["pv"]
        assert pv["fields"]==FIELDS and set(map(int,pv["observations"]))==set(CTX)
        for ctx in CTX:
            values=pv["observations"][str(ctx)]
            assert len(values)==48
            for layer,fields in enumerate(values):
                n,f,m,r0,r1,r2,d,nf=fields
                assert n>0 and nf>0 and all(x>=0 and math.isfinite(x) for x in fields)
                def point(err,norm=n,fp8=False):
                    return dict(index=row["index"],domain=row["domain"],context=ctx,
                        layer=layer,fp8=fp8,err=err,norm=norm,l2=math.sqrt(err/norm))
                matched.append(point(f))
                repeated["frozen"].append(point(r0))
                repeated["fp16"].append(point(r1,nf))
                if ctx>8192 and layer not in mask["base"]:
                    repeated["fp8"].append(point(r2,nf,True))
                else:
                    assert m==f and d==r2==0
                for name,layers in policies.items():
                    use=ctx>8192 and layer not in layers
                    points[name].append(point(m if use else f,n,use))
                    incremental[name].append(point(d if use else 0,nf,use))
    out=dict(indices=head["indices"],gpu=head["gpu"],matched=report_points(matched),
             repeated={k:differences(v) for k,v in repeated.items()})
    for name,layers in policies.items():
        mixed=points[name]
        active=[r for r in mixed if r["fp8"]]
        assert len(active)==48*3*(48-len(layers)) and len(mixed)==9216
        out[name]=dict(protected=layers,**report_points(mixed),
           fp8=summary(active),fp16=summary([r for r in mixed if not r["fp8"]]),
           versus_matched=report_points(incremental[name]),
           active_versus_matched=summary([r for r in incremental[name] if r["fp8"]]),
           by_layer={str(k):summary([r for r in mixed if r["layer"]==k]) for k in range(48)})
    return out,points


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    out,_=compare(args.source)
    args.out.write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
    print(out["repeated"])
    for name in ("matched","pv","guarded"):
        print(name,out[name]["all"])
