"""Export only aggregate counts. Requires a verified 16-development-prompt M191."""
import json
from pathlib import Path
import sys

from ffn_witness import verify


def measure(rows):
    summary=verify(rows)
    census=[v["census"] for v in rows]
    assert [r["fit"] for r in census]==[True]*8+[False]*8
    widths=[1,4,8,16,32,64]
    assert all(c["widths"]==widths for c in census)
    evaluation=census[8:]
    report=dict(verified=True,diagnostic=True,protocol="first eight fit, last eight screen",
                observer=summary["observer"],layers=48,steps=127,counts="values covered",
                gate="stored INT8",down="offline half-step threshold on stored BF16 product",
                peak_zero=sum(v["peak_zero"] for v in evaluation),
                near_half_step=sum(v["near_boundary"] for v in evaluation),widths=widths,results={})
    for name,k,routes in (("gate",2048,1),("down",768,8)):
        per_layer=8*127*k*routes
        n=48*per_layer
        data=report["results"][name]=dict(values=n)
        for label in (name,name+"_sorted"):
            planes=[c[label] for c in evaluation]
            assert all(len(p)==48 and all(len(a)==len(widths) for a in p) for p in planes)
            layer=[[sum(p[i][j] for p in planes) for j in range(len(widths))] for i in range(48)]
            assert all(per_layer>=v[0]>=v[-1]>=0 and v==sorted(v,reverse=True) for v in layer)
            assert all(v[j]%g==0 for v in layer for j,g in enumerate(widths))
            count=[sum(t) for t in zip(*layer)]
            data["observed" if label==name else "sorted"]=dict(
                counts=count,percentage=[100*z/n for z in count],
                max_layer_percentage=[100*max(t)/per_layer for t in zip(*layer)])
        bound=census[-1]["fixed_upper"][name]
        for variant in ("observed","sorted"):
            q=data[variant]["counts"]
            assert q[0]==bound[0] and all(a<=b<=n for a,b in zip(q,bound))
        data["optimistic_fixed_bound"]=dict(counts=bound,percentage=[100*z/n for z in bound])
    return report


if __name__=="__main__":
    job,dest=map(Path,sys.argv[1:])
    plan=json.loads((job/"ffn-plan.json").read_bytes())
    assert plan["code_census"] and plan["value_audit"] and plan["audit_dev"]
    rows=json.loads((job/"ffn-value-rows.json").read_bytes())
    dest.write_text(json.dumps(measure(rows),indent=2)+"\n")
