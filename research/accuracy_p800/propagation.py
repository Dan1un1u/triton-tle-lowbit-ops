"""Track the same PV intervention through O, post-norm, expert choice and residual.

Full outputs are read from the XPU. Top8 for uninstrumented rows is a CPU
reconstruction, checked against sampled device IDs. It must be labelled as
such in reports. One observation per (question, layer, prefill chunk).
"""
import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from components import MODEL
from experts import Matrix, nearest
from route_boundary import changes, count, ranks
from trajectory import open_trace, read, routes, save


def energy(x):
    return float(x.float().square().sum(dtype=torch.float64))


def error(a,b):
    return [energy(b.float()-a.float()),energy(a)]


def report(anchor, live, snapshots, layer, positions, model, cfg):
    tag = f"model.layers.{layer}."
    w = model.get(tag+"post_attention_layernorm.weight").float()
    gate = model.get(tag+"mlp.gate.weight").float()
    skip = anchor["hidden"].float()
    if layer:
        skip = nearest(skip+anchor["residual"].float())
    positions = torch.tensor(positions)
    predicted,measured=[],[]
    errors=[]
    for probe, obs in zip(live,snapshots):
        assert torch.equal(skip[positions],obs["mlp_residual"].float())
        assert torch.equal(probe["output_proj"][positions],obs["mlp_value"])
        fp = skip + probe["output_proj"].float()
        inv = torch.rsqrt(fp.square().mean(-1,keepdim=True)+cfg["rms_norm_eps"])
        residual = nearest(fp)
        assert torch.equal(residual,probe["residual"].float())
        norm = nearest(nearest(fp*inv)*w)
        logits = nearest(norm@gate.T)
        mask = ranks(logits)
        _,real,gap = routes(obs)
        predicted.append(mask)
        measured.append(real)
        top = logits.topk(9,dim=1).values
        errors.append(dict(logit=error(obs["router"],logits[positions]),
                           norm=error(obs["post_norm"],norm[positions]),
                           top8_disagree=count(changes(real,mask[positions])),
                           low_index_disagree=count(changes(real,ranks(obs["router"].float()))),
                           checks=len(real)))
        if len(errors)==1:
            left_gap = top[:,7]-top[:,8]
            real_gap = gap
    mov = changes(*predicted)
    device = changes(*measured)
    x,y = live
    context = (x["context"]!=y["context"]).view(8192,-1).any(-1)
    active = (x["output_proj"]!=y["output_proj"]).any(-1)
    assert not (mov&~active).any() and not (active&~context).any()
    aggregate={}
    for key,mask in (("changed",mov),("same",~mov)):
        if mask.any():
            items = {k:error(x[k][mask],y[k][mask]) for k in ("context","output_proj","mlp_out","residual")}
            total = [z["mlp_out"][mask].float()+z["residual"][mask].float() for z in (x,y)]
            items["after_skip"]=error(*total)
            aggregate[key]=items
    return dict(rows=len(mov),context_changed=count(context),projection_changed=count(active),
                predicted=count(mov),predicted_tight=count(mov&(left_gap<=.03125)),
                predicted_tied=count(mov&(left_gap==0)),observed=count(device),
                observed_tight=count(device&(real_gap<=.03125)),matched_observed=len(device),
                validation=errors,energy=aggregate)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out","models","b","ec","fc"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    docs=[read(d/"results/study.json") for d in (args.b,args.ec,args.fc)]
    assert all(x["completed"] and x["teacher_forced"] for x in docs)
    assert [d["arm"] for d in docs] == ["B","E","F"] and len({x["device_uuid"] for x in docs})==1
    ids=[{s["case"]:s for s in d["observations"]} for d in docs]
    assert set(ids[1])==set(ids[2])
    records = []
    with ExitStack() as stack:
        model=Matrix(args.models/MODEL,stack,False)
        cfg=read(args.models/MODEL/"config.json")
        for i,c in ids[1].items():
            assert all(v[i]["cascade"] and v[i]["matched"] for v in ids[1:])
            for k in ("request","page","teacher_digest"):
                assert len({v[i][k] for v in ids})==1
            b,e,f=[s/"trace-private"/str(i) for s in (args.b,args.ec,args.fc)]
            samples=[open_trace(s/"observations.pt") for s in (e,f)]
            pos=samples[0]["positions"]
            assert samples[1]["positions"]==pos
            for layer in c["layers"]:
                for chunk in (3,4):
                    anchor=open_trace(b/f"layer{layer:02d}-block{chunk}.pt")
                    live=[open_trace(s/f"out-{layer:02d}-{chunk}.pt") for s in (e,f)]
                    snapshots=[t["rows"][layer,chunk] for t in samples]
                    rec=report(anchor,live,snapshots,layer,pos,model,cfg)
                    records.append(dict(case=i,layer=layer,chunk=chunk,**rec))
                    print("CASCADE",i,layer,chunk,rec["predicted"],rec["observed"],flush=True)
    assert len(records)==40
    save(args.out,dict(records=records))


if __name__=="__main__":
    main()
