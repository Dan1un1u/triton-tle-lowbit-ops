"""Paired counterfactuals at the post-Attention RMSNorm and router boundary.

Use measured IDs, not argmax of fake scores. CPU candidates are reported as
diagnostics, not XPU model results. No hidden-state data leaves the server.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path

import torch

from components import MODEL
from experts import Matrix, nearest, truncate
from trajectory import open_trace, read, relative, routes, save


def count(x):
    return int(x.sum())


def ranks(logits, high_index=False):
    z = logits.flip(1) if high_index else logits
    p = torch.argsort(z, descending=True, dim=1, stable=True)[:, :8]
    return torch.zeros_like(logits, dtype=torch.bool).scatter_(1, 127-p if high_index else p, True)


def changes(a,b):
    return (a!=b).any(1)


def sample(b, f, model, cfg, layer):
    def rows(obs):
        keys = ("mlp_residual","mlp_value","post_residual","post_norm","router","mlp_out","ids","route_w")
        return {k: torch.cat([one["rows"][layer,j][k] for one in obs for j in range(1,5)]) for k in keys}
    x,y = map(rows, (b, f))
    assert all(torch.equal(x[k],y[k]) for k in ("mlp_residual","mlp_value"))
    _,p,g = routes(x)
    _,q,h = routes(y)
    a,b = (z["router"].float() for z in (x,y))
    assert a.shape == b.shape == p.shape
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    diff = changes(p,q)
    tied = (g==0) | (h==0)
    data = dict(layer=layer,rows=len(diff),changed=count(diff),tie_either=count(tied),
                changed_tied=count(diff&tied),changed_non_tied=count(diff&~tied),
                changed_equal_logits=count(diff&~changes(a,b)),both_tie=count(diff&(g==0)&(h==0)),
                changed_logit_rows=count(changes(a,b)),changed_tight=count(diff&(g<=.03125)))
    for name,z,mask in (("native",a,p),("custom",b,q)):
        mismatched = z.masked_fill(~mask,torch.inf).amin(1) < z.masked_fill(mask,-torch.inf).amax(1)
        data[name] = dict(selected_below_top8=count(mismatched))
        for larger in (False,True):
            v = ranks(z, larger)
            data[name]["high_index" if larger else "low_index"] = count(changes(v,mask))

    # How often do the two implementations differ when each sees the other's measured
    # logits? Simulate deterministic tie breaking both ways instead of assuming an ABI.
    data["both_low"] = count(changes(ranks(a),ranks(b)))
    data["both_high"] = count(changes(ranks(a,True),ranks(b,True)))
    def bucket(mask):
        z = {}
        for key in ("post_norm","router","mlp_out"):
            z[key] = relative(x[key][mask],y[key][mask]) if mask.any() else None
        left,right = [r["mlp_out"].float()+r["post_residual"].float() for r in (x,y)]
        z["layer_out"] = relative(left[mask],right[mask]) if mask.any() else None
        return z
    data["set_changed"] = bucket(diff)
    data["same_set"] = bucket(~diff)
    prefix = f"model.layers.{layer}."
    w=model.get(prefix+"post_attention_layernorm.weight").float()
    router=model.get(prefix+"mlp.gate.weight").float()
    assert router.shape == (128,2048)
    r = x["mlp_value"].float()+x["mlp_residual"].float()
    def rm(v):
        return v*torch.rsqrt(v.square().mean(1,keepdim=True)+cfg["rms_norm_eps"])

    calc={"native_measured":x["post_norm"].float(), "custom_measured":y["post_norm"].float()}
    for name, add in (("fp",r),("rne",nearest(r)),("rtz",truncate(r))):
        v = rm(add)
        for variant, op in (("one_rne",nearest(v*w)),("two_rne",nearest(nearest(v)*w)),
                            ("one_rtz",truncate(v*w)),("two_rtz",truncate(truncate(v)*w))):
            calc[name+"_"+variant] = op
    # Native fused residual writes a nearest/ties-away BF16 residual.
    # Its mean-square still uses the unrounded addition.
    def away(t):
        return (((t.contiguous().view(torch.int32) + 32768) & -65536)
                .view(torch.float32))
    residual = away(r)
    peak = torch.rsqrt(r.square().mean(1,keepdim=True)+cfg["rms_norm_eps"])
    data["residual"] = dict(values=r.numel(),
        rne_vs_native=count(nearest(r)!=x["post_residual"]),
        away_vs_native=count(residual!=x["post_residual"]),
        rne_vs_custom=count(nearest(r)!=y["post_residual"]),
        all_changes_on_ties=count((nearest(r)!=residual)&((r.contiguous().view(torch.int32)&65535)!=32768))==0)
    calc["aligned_nearest"] = nearest((residual*peak)*w)
    calc["aligned_away"] = away((residual*peak)*w)
    calc["numerator_rne"] = nearest((nearest(r)*peak)*w)
    data["post"] = {}
    for name, act in calc.items():
        z = act@router.T
        rec = {"post_vs_native":relative(x["post_norm"],act),
               "post_vs_custom":relative(y["post_norm"],act)}
        for key, logits in (("fp",z),("rne",nearest(z)),("rtz",truncate(z))):
            rec[key] = dict(relative_native=relative(a,logits),relative_custom=relative(b,logits),
                            native_low=count(changes(p,ranks(logits))),
                            native_high=count(changes(p,ranks(logits,True))),
                            custom_low=count(changes(q,ranks(logits))),
                            custom_high=count(changes(q,ranks(logits,True))))
        data["post"][name]=rec
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","models","native","custom"):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    l,r = [read(d/"results/study.json") for d in (args.native,args.custom)]
    assert l["completed"] and r["completed"] and l["teacher_forced"] and r["teacher_forced"]
    assert l["device_uuid"]==r["device_uuid"] and l["arm"]=="B" and r["arm"] in ("F","U")
    selected = [s for s in r["observations"] if s["matched"] and not s["cascade"]]
    cases = [s["case"] for s in selected]
    layers = sorted(set.intersection(*(set(v["layers"]) for v in selected)))
    assert len(cases)==4 and len(layers)==5
    traces = [[open_trace(d/"trace-private"/str(i)/"observations.pt") for i in cases]
              for d in (args.native,args.custom)]
    with ExitStack() as stack:
        model = Matrix(args.models/MODEL, stack, False)
        cfg = read(args.models/MODEL/"config.json")
        stats = [sample(*traces,model,cfg,j) for j in layers]
    print("ROUTER", [r["changed"] for r in stats], flush=True)
    save(args.out,dict(cases=cases, data=stats))


if __name__ == "__main__":
    main()
