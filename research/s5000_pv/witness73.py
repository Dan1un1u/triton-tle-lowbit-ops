"""Capture one already-selected layer during an untimed replay, then check on CPU.

Only hashes and relative errors leave the private work area. The original
candidate and frozen results are saved before running the extra FP16 control.
"""
import hashlib
import json
import math
from pathlib import Path

import torch


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def fingerprint(h):
    return {k:digest(h[k]) for k in ("q","q_scale","k","k_scale","v","v_scale","page_ids")}


class Witness:
    def __init__(self,index,layer):
        self.index=index
        self.layer=layer

    def begin(self):
        self.rows={}

    def append(self,parent,pos,args,output,original):
        if pos!=self.layer:
            return
        assert parent.scan and not parent.matched and pos not in parent.protect
        from .sharing56 import snapshot
        ctx=args[-2]
        path=Path("/results/witness73")/str(ctx)
        path.parent.mkdir(mode=0o700,exist_ok=True)
        assert ctx not in self.rows
        snapshot(args,pos,path)
        # The model receives the untouched frozen result, just as it does in
        # regular --layer-audit. The additional measurement runs after both.
        first=output.detach().cpu().contiguous()
        ref=original.detach().cpu().contiguous()
        fp=parent.fp_ws(args,*parent.guard_paths)
        assert fp.parts is parent.fplib
        matched=torch.empty_like(output)
        fp.run(matched)
        tensors=dict(candidate=first,frozen=ref,matched=matched.cpu().contiguous())
        torch.save(tensors,path/"outputs.pt")
        src=torch.load(path/f"prefill-kv{ctx}-layer{pos}.pt",weights_only=True,map_location="cpu")
        self.rows[ctx]=dict(inputs=fingerprint(src),outputs={a:digest(v) for a,v in tensors.items()})

    def finish(self):
        assert set(self.rows)=={16384,24576,32768}
        result=dict(index=self.index,layer=self.layer,observed=self.rows)
        with Path("/results/witness73/record.json").open("x") as file:
            json.dump(result,file)
        return result


def stats(err,norm):
    err,norm=err.tolist(),norm.tolist()
    assert len(err)==len(norm)==32 and min(norm)>0 and min(err)>=0
    return dict(err2=sum(err),norm2=sum(norm),l2=math.sqrt(sum(err)/sum(norm)),
                heads=[math.sqrt(x/y) for x,y in zip(err,norm,strict=True)])


@torch.no_grad()
def evaluate(root,history,fp):
    from reference import reference
    torch.set_num_threads(5)
    info=json.loads((root/"record.json").read_bytes())
    layer=info["layer"]
    results={}
    for ctx in (16384,24576,32768):
        directory=root/str(ctx)
        data=torch.load(directory/f"prefill-kv{ctx}-layer{layer}.pt",map_location="cpu",weights_only=True)
        y=torch.load(directory/"outputs.pt",map_location="cpu",weights_only=True)
        row=info["observed"][str(ctx)]
        assert layer==data["layer"] and ctx==data["context"] and fingerprint(data)==row["inputs"]
        assert {a:digest(v) for a,v in y.items()}==row["outputs"]
        assert all(v.shape==(8192,32,128) and v.dtype==torch.bfloat16 and torch.isfinite(v).all()
                   for v in y.values())
        def energy(a):
            return a.float().square().sum((0,2),dtype=torch.float64)
        pairs={}
        for a,b in (("candidate","frozen"),("matched","frozen"),("candidate","matched")):
            pairs[a+" vs "+b]=stats(energy(y[a].float()-y[b].float()),energy(y[b]))
        for arm,variant in (("candidate",history),("matched",fp)):
            mixed=arm=="candidate"
            factor=16 if mixed and layer in (22,23,24,25) else 1
            diff=torch.zeros(32,dtype=torch.float64)
            norm=torch.zeros_like(diff)
            count=0
            for head,rows,z in reference(data,variant,32,factor,mixed and layer==0):
                diff[head]+=(y[arm][rows,head].float()-z.float()).square().double().sum()
                norm[head]+=z.float().square().double().sum()
                count+=z.numel()
            result=stats(diff,norm)
            assert count==33554432 and result["l2"]<.01
            pairs[arm+" vs reference"]=dict(result,elements=count,variant=variant)
        results[ctx]=pairs
        print("layer",layer,ctx,{k:round(x["l2"],8) for k,x in pairs.items()},flush=True)
    return dict(info,metrics=results)


if __name__=="__main__":
    import sys
    root=Path("/work")
    assert __debug__ and len(sys.argv)==3
    obj=evaluate(root,*sys.argv[1:])
    with (root/"cpu.json").open("x") as f:
        json.dump(obj,f,allow_nan=False)
