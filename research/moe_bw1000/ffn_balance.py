"""M31. Same executable and identical work, permuting CTA descriptors only."""
import json
from pathlib import Path
import torch
from bench_five import paired
import ffn_candidate as cand
import ffn_ops as ops
from moe_next import binary_id
from ffn_ordering import variants


def study(paths,r,args,load):
    assert "px27" in r["arms"]
    r.update(diagnostic=True,meaning="same HSACO. Descriptors supplied ready. No CPU timing credit.")
    for path in paths:
        d=load(path)
        packets,layout=variants(d["counts"].cpu().tolist())
        stats=dict(site=d["call"],load=layout)
        reg=ops.maps(d["counts"])
        alt={n:(*reg[:2],torch.tensor(v,dtype=torch.int32,device=d["x"].device))
             for n,v in packets.items()}
        assert torch.equal(alt["original"][-1],cand.mapped(reg,"px27")[-1])
        for op in ("gate","down"):
            if op=="gate":
                expected=ops.gate(d,reg)
                def run(meta,k=None):
                    return cand.project(d,meta,"px27",k)
            else:
                expected=d["down"]
                def run(meta,k=None):
                    return cand.restore(d["mid"],d["scale"],d["dw"],d["dws"],meta,"px27",k)
            calls={}
            for name,meta in alt.items():
                stamp={}
                z=run(meta,stamp)
                code=binary_id(stamp[op])
                assert r["binaries"].setdefault(op,code)==code
                assert torch.equal(z.view(torch.int16),expected.view(torch.int16))
                calls[name]=lambda x=meta:run(x)
            rec,outs=paired(calls,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(v.view(torch.int16),expected.view(torch.int16)) for v in outs.values())
            stats[op]=rec
            print("order",d["call"],op,rec["median_us"],flush=True)
            del z,outs,expected
        stats["verified"]=True
        r["tests"].append(stats)
        del d
    r["verified"]=True
    Path("ffn-balance.json").write_text(json.dumps(r,allow_nan=False)+"\n")
