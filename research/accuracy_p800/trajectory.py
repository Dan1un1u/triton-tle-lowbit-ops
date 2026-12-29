"""Summarize real, teacher-forced graph replays without exporting logits or text.

Use the natural run of the teacher as the first argument after the output
directory. Other arguments are trace runs on exactly the same trajectory.
Local interventions are reported separately and never scored as model outputs.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_bytes())


def open_trace(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save(path, data):
    assert not path.exists()
    path.write_text(json.dumps(data,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n")


def relative(u, v):
    u, v = u.float(), v.float()
    assert u.shape == v.shape and torch.isfinite(u).all() and torch.isfinite(v).all()
    d = float(u.norm())
    if d == 0:
        return 0. if torch.equal(u,v) else None
    return float((u-v).norm())/d


def routes(x):
    ids = x["ids"].reshape(-1,8).long()
    assert 0 <= int(ids.min()) <= int(ids.max()) < 128
    w = x["route_w"].reshape(-1,8).float()
    dense = torch.zeros((len(ids),128)).scatter_(1,ids,w)
    mask = torch.zeros_like(dense,dtype=torch.bool).scatter_(1,ids,True)
    assert (mask.sum(1)==8).all() and (w >= 0).all()
    margins = x["router"].float().topk(9,dim=1).values
    return dense,mask,margins[:,7]-margins[:,8]


def compare_at(left,right,match):
    def pair(k):
        return torch.cat([x[k].view(len(x[k]),-1) for x in left]), torch.cat(
               [x[k].view(len(x[k]),-1) for x in right])

    names = set.intersection(*(set(x) for x in left+right))
    fields = ("hidden", "residual", "input_norm", "qkv", "q_norm", "k_norm", "query", "key",
              "value", "context", "output_proj", "mlp_value", "mlp_residual", "post_norm", "router",
              "mlp_out", "post_residual")
    obs = {k:relative(*pair(k)) for k in fields if k in names}
    if "qkv" in names:
        q,k,v = zip(*(x.split((4096,512,512),1) for x in pair("qkv")))
        obs.update(q_project=relative(*q),k_project=relative(*k),v_project=relative(*v))
    if match:
        assert all(obs[k] == 0. for k in ("hidden","query","key","value","mlp_residual","mlp_value"))
        assert obs.get("residual",0.)==0.
    r1,r2 = pair("post_residual")
    m1,m2 = pair("mlp_out")
    obs["residual_plus_mlp"] = relative(m1.float()+r1.float(),m2.float()+r2.float())
    u,v = pair("context")
    rows = (u.float()-v.float()).norm(dim=1)/u.float().norm(dim=1).clamp_min(1e-12)
    obs["context_p95"] = float(rows.quantile(.95))
    obs["context_last"] = relative(u[-1],v[-1])
    assert {"ids","route_w","router"} <= names
    d,e = [{k:pair(k)[j] for k in ("ids","route_w","router")} for j in range(2)]
    a,x,gap = routes(d)
    b,y,_ = routes(e)
    changed = (x!=y).any(1)
    obs["routes"] = dict(count=len(x),changed=int(changed.sum()),replaced=int((x&~y).sum()),
                         weights_l2=relative(a,b),router_ties=int((gap==0.).sum()),
                         small_margin_changed=int((changed&(gap<=.03125)).sum()),
                         small_margin=int((gap<=.03125).sum()))
    return obs


def logit_comparison(left,right,before_eos):
    assert left["teacher"] == right["teacher"]
    y = torch.tensor(left["teacher"],dtype=torch.long)
    a,b = left["logits"].float(),right["logits"].float()
    assert a.shape==b.shape==(128,151936)
    pa,pb = left["picked"],right["picked"]
    assert all(torch.equal(u.amax(1),u.gather(1,p[:,None]).view(-1)) for u,p in ((a,pa),(b,pb)))
    assert torch.equal(pa,y), "the reference instrumentation changed natural decisions"
    fork = torch.nonzero(pa!=pb).flatten()
    first = int(fork[0]) if len(fork) else -1
    top = [x.topk(2,dim=1).values for x in (a,b)]
    ma,mb = [v[:,0]-v[:,1] for v in top]
    def margins(i):
        return dict(index=i, gap_left=float(ma[i]),gap_right=float(mb[i]),
                    left_gap_to_right_choice=float(a[i,pa[i]]-a[i,pb[i]]),
                    right_gap_to_left_choice=float(b[i,pb[i]]-b[i,pa[i]]),
                    l2=relative(a[i],b[i]))
    # Teacher-forced positions after the first divergence are conditional on y.
    return dict(prefill=margins(0),first=margins(first) if first>=0 else None,
                by_teacher_eos=0<=first<=before_eos, count=int(len(fork)), logits_l2=relative(a,b),
                ties=[int((m==0).sum()) for m in (ma,mb)],
                prefix=int(min(128,before_eos+1)),
                gap_series=[[float(v),float(w),int(s)] for v,w,s in zip(ma,mb,pa!=pb)])


def read_run(folder,teacher):
    meta = read(folder/"results/study.json")
    assert meta["teacher_forced"] and meta["completed"] and not meta["natural"] and not meta["timing"]
    assert meta["device_uuid"]==teacher["device_uuid"]
    assert all(x["graph"]==127 and x["rows"]==192 and x["logits"]==128 for x in meta["observations"])
    return meta, {x["case"]:x for x in meta["observations"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("natural",type=Path)
    p.add_argument("reference",type=Path)
    p.add_argument("trace",type=Path,nargs="+")
    args = p.parse_args()
    args.out.mkdir()
    natural = read(args.natural/"results/study.json")
    assert natural["completed"] and not natural.get("teacher_forced")
    t,idx = read_run(args.reference,natural)
    assert t["arm"]==t["source"] and not any(x["matched"] for x in idx.values())
    teacher = {x["case"]:x for x in natural["samples"] if x["arm"]==t["source"] and x["phase"]=="main"}
    for dst in args.trace:
        other,tidx = read_run(dst,natural)
        assert t["source"]==other["source"] and set(tidx)<=set(idx)
        for case,rec in tidx.items():
            islocal = rec["matched"]
            assert not rec.get("cascade",False), "use the paired cascade comparison"
            ref = idx[case]
            for key in ("teacher_digest","page","request"):
                assert rec[key]==ref[key]
            assert rec["page"]==teacher[case]["page"] and rec["request"]==teacher[case]["input_hash"]
            files = [d/"trace-private"/str(case)/"observations.pt" for d in (args.reference,dst)]
            left,right = map(open_trace,files)
            assert left["positions"]==right["positions"] and left["teacher"]==right["teacher"]==teacher[case]["ids"]
            assert left["picked"].tolist()==left["teacher"]
            series = {}
            for layer in range(48):
                if islocal and layer not in rec["layers"]:
                    continue
                rows = [[x["rows"][layer,b] for b in range(1,5)] for x in (left,right)]
                series[layer] = compare_at(*rows,islocal)
                series[layer]["tail"] = compare_at([rows[0][-1]],[rows[1][-1]],islocal)
            out = dict(case=case,task=teacher[case]["domain"],labels=t["arm"]+other["arm"],matched=islocal,
                       reference=t["source"],positions_per_chunk=len(left["positions"]),layers=series)
            if not islocal:
                out["logits"] = logit_comparison(left,right,teacher[case]["score"]["response_tokens"])
            print("COMPARE",dst.name,case,"shared inputs" if islocal else "trajectory",flush=True)
            save(args.out/f"{dst.name}-{case:03d}.json",out)
            del left,right,rows
    print("DONE",flush=True)


if __name__ == "__main__":
    main()
