"""Measure the XPU output after fixing only the selected expert identities.

Use reference activations and compare actual complete tensors for the same
block and layer. Conditioning on these fixed inputs is essential. It does
not measure the downstream answer score of a changed model.
"""
import argparse
from pathlib import Path
import math

import torch
from membership import transplant
from propagation import error
from trajectory import open_trace, read, save


def collect(folders,case,layer,chunk,observations):
    orig,base,e,f = [open_trace(d/f"out-{layer:02d}-{chunk}.pt") for d in folders]
    # E, F are original; e, f are fresh membership reruns. In f the live
    # logits and weights are from F, expert membership is repaired toward E.
    for x,y in ((orig,e),(base,f)):
        for tag in ("context","output_proj","residual"):
            assert torch.equal(x[tag],y[tag]), (case,layer,chunk,tag)
    assert torch.equal(orig["mlp_out"],e["mlp_out"])
    i,j = [open_trace(d/f"ids-{layer:02d}-{chunk}.pt") for d in folders[2:]]
    u = transplant(j,i)
    assert torch.equal(u,f["restored"])
    for obs,current,ids in zip(observations,(e,f),(i,j)):
        sampled=obs["positions"]
        row=obs["rows"][layer,chunk]
        assert torch.equal(ids[sampled],row["ids"])
        assert torch.equal(current["top_weights"][sampled],row["route_w"])
    swaps=(j!=u).sum(1)
    changed=swaps>0
    # Non-affected rows establish the cost of a possibly different packed order.
    record=dict(case=case,layer=layer,chunk=chunk,rows=len(j),changed=int(changed.sum()),
                multiple=int((swaps>1).sum()),swapped=int(swaps.sum()),
                outside_changed=int((f["mlp_out"][~changed]!=base["mlp_out"][~changed]).any(-1).sum()))
    for key,subset in (("same",~changed),("different",changed)):
        if not bool(subset.any()):
            continue
        values={}
        for mode in ("mlp","after_skip"):
            y,z,z_fixed = [(x["mlp_out"][subset].float() +
                                  (x["residual"][subset].float() if mode=="after_skip" else 0.))
                             for x in (orig,base,f)]
            values[mode] = dict(before=error(y,z),after=error(y,z_fixed),intervention=error(z,z_fixed))
        record[key]=values
    return record


def summarize(rows):
    total = {k:sum(row[k] for row in rows) for k in ("rows","changed","multiple","swapped","outside_changed")}
    def ss(which,mode,edge,kind):
        return sum(row[tag][mode][edge][kind] for row in rows for tag in which if tag in row)
    for mode in ("mlp","after_skip"):
        result={}
        for name,items in (("all",("same","different")),("affected",("different",)),("unchanged",("same",))):
            values={}
            for edge in ("before","after","intervention"):
                n,d = (ss(items,mode,edge,k) for k in (0,1))
                values[edge]=dict(squared=n,base=d,l2=math.sqrt(n/d) if d else None)
            orig=values["before"]["squared"]
            values["fraction_error_energy_removed"]=1-values["after"]["squared"]/orig if orig else None
            result[name]=values
        result["energy_on_changed_rows"]=result["affected"]["before"]["squared"]/result["all"]["before"]["squared"]
        total[mode]=result
    return total


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("runs",type=Path,nargs=4,metavar="RUN",help="original E F, recorded E, restored F")
    args=p.parse_args()
    runs=[read(d/"results/study.json") for d in args.runs]
    assert all(d["completed"] and d["teacher_forced"] for d in runs)
    assert len({d["device_uuid"] for d in runs})==1
    assert [d["arm"] for d in runs]==list("EFEF")
    groups=[{r["case"]:r for r in d["observations"]} for d in runs]
    rows=[]
    for i,r in groups[0].items():
        info=[d[i] for d in groups]
        assert all(t["matched"] and t["cascade"] for t in info)
        assert info[2]["members"]=="record" and info[3]["members"]=="restore"
        for key in ("request","page","teacher_digest"):
            assert len({v[key] for v in info})==1
        folders=[d/"trace-private"/str(i) for d in args.runs]
        obs=[open_trace(d/"observations.pt") for d in folders[:2]]
        for layer in r["layers"]:
            for c in (3,4):
                data=collect(folders,i,layer,c,obs)
                rows.append(data)
                print("MEMBERS",i,layer,c,data["changed"],data["outside_changed"],flush=True)
    assert len(rows)==40
    totals={str(k):summarize([x for x in rows if k=="all" or x["chunk"]==k]) for k in (3,4,"all")}
    print("VERIFIED",totals["all"]["rows"],totals["all"]["changed"])
    save(args.out,dict(totals=totals, by_layer=rows))


if __name__=="__main__":
    main()
