"""Real layer 0, same frozen projection and same compiled PV pair as serving."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
import fp_seal
import seal
from v_policy import ZeroCenter
from runtime import Workspace
from graph import read, capture_graph, time_graphs
from float_path import FloatWorkspace
from trial import diff


def check(h,fp,d):
    proof,guard=seal.verify(h),fp_seal.verify(fp)
    assert h.name.startswith("e4-")
    libs=[x/"candidate.so" for x in seal.paths(h)]
    flibs=[x/"candidate.so" for x in fp_seal.paths(fp,guard)]
    d.mkdir(exist_ok=False)
    result=dict(proof=proof,guard=guard,cases=[])
    meta={}
    for ctx in (16384,24576,32768):
        data=read(ctx,0)
        ops={}
        records={}
        for kind,cls in (("fp",FloatWorkspace),("mean",Workspace),("zero",ZeroCenter)):
            ws=cls(data,*flibs) if kind=="fp" else cls(data,*libs,h.name)
            y=torch.empty_like(ws.q.codes,dtype=torch.bfloat16)
            def op(w=ws,out=y,prev=meta.get(kind)):
                return w.run(out) if prev is None else w.run(out,prev)
            expected=op().cpu()
            assert torch.isfinite(expected).all()
            if kind=="fp":
                ref=expected
            elif ctx==16384:
                meta[kind]=ws.meta.clone()
            if kind=="zero":
                assert not ws.meta[:512].count_nonzero()
                assert torch.equal(ws.meta[512:],meta['mean'][512:])
                if ctx==32768:
                    torch.save(expected,d/(h.name+".pt"))
            graph,_=capture_graph(torch.musa,op)
            for i in range(32):
                y.fill_(float("nan"))
                ws.state.fill_(i-5.)
                if kind!="fp":
                    ws.meta.fill_(float("nan"))
                graph.replay()
                assert torch.equal(y.cpu(),expected)
            records[kind]=dict(l2=diff(expected,ref),digest=hashlib.sha256(expected.view(torch.uint8).numpy()).hexdigest())
            ops[kind]=op
        timing=time_graphs(ops,31,4)
        result["cases"].append(dict(context=ctx,records=records,**timing))
        print(ctx,records["zero"],timing["median_ms"],flush=True)
    (d/"op.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("hist","fp","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    check(a.hist,a.fp,a.out)
