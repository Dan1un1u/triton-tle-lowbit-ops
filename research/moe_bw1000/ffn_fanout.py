"""M145. Change the number of expert panels fetched at fixed routed work.

All copies contain the exact same data. Neither the reference nor the alias
arm is the actual model. Only expert identifiers differ across the timed
launches. There are no timed transformations or changed activation addresses.
"""
import json
from pathlib import Path

import torch

from bench_five import paired
import ffn_ops as ops
from ffn_candidate import mapped, project, restore
from ffn_pitch_live import prepare
from ffn_dw_live import pack_checked
from moe_next import binary_id


def study(paths,r,args,load):
    arm="p_u1"
    r.update(diagnostic=True,scope="synthetic weights only; actual route order, counts and activations")
    assert r["arms"][-1]==arm
    for path in paths:
        d=load(path)
        data=prepare(d,arm,{})
        count=d["counts"]
        packet=mapped(ops.maps(count),arm)[2]
        assert packet.numel()==639
        n=packet>>23
        e=(packet>>16)&127
        assert int(n.sum())==65536 and int(n.max())==128
        assert torch.equal(torch.zeros_like(count).scatter_add_(0,e.long(),n.to(count.dtype)),count)
        anchor=int(count.argmax())
        def clone_one(key):
            a=d[key].view(128,-1)
            return a[anchor:anchor+1].expand_as(a).clone().view_as(d[key])
        data.update(w=clone_one("w"),ws=clone_one("ws"))
        down=pack_checked(clone_one("dw"),60)
        step=clone_one("dws")
        # Aliasing ALL is a data-movement control with one working set.
        # Aliasing only the shortest experts targets capacity misses on tails.
        masks={"all_unique":0,"short32":32,"short128":128,"one":8192}
        meta={}
        result={"site":d["call"],"active":int((count>0).sum()),"panels":{}}
        for label,limit in masks.items():
            alias=(count[e.long()]<=limit)&(n>0)
            f=torch.where(alias,anchor,e)
            aliased=(packet&~(127<<16)) | (f<<16)
            assert torch.equal(aliased&~(127<<16),packet&~(127<<16))
            if not limit: assert torch.equal(packet,aliased)
            assert int(f[n>0].max())<128
            result["panels"][label]=int(torch.unique(f[n>0]).numel())
            meta[label]=(None,None,aliased)
        assert result["panels"]["all_unique"]==result["active"] and result["panels"]["one"]==1
        for part in ("gate","down"):
            handles={}
            def run(q):
                if part=="gate":
                    return project(data,q,arm,handles)
                return restore(d["mid"],d["scale"],down,step,q,arm,handles)
            fns={k:lambda q=q:run(q) for k,q in meta.items()}
            first=None
            for fn in fns.values():
                got=fn()
                kernel=binary_id(handles[part])
                r["binaries"].setdefault(part,kernel)
                assert kernel==r["binaries"][part]
                if first is None:
                    first=got
                    assert torch.isfinite(got).all()
                assert torch.equal(got.view(torch.int16),first.view(torch.int16))
            timing,actual=paired(fns,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(x.view(torch.int16),first.view(torch.int16)) for x in actual.values())
            result[part]=timing
            print("alias",d["call"],part,result["panels"],timing["median_us"],flush=True)
            del first,got,actual
        r["tests"].append(result)
        del d,data,down,step
    r["verified"]=True
    Path("ffn-fanout.json").write_text(json.dumps(r,allow_nan=False)+"\n")
