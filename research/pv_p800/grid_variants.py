"""Diagnostic only: vary the number of packed risk groups on true 24K/32K inputs.

A replay of a previously compiled launcher is a numerical experiment limited
to this exact five-kernel family. Never replace the general FlagTree cache.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import inspect
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import vllm_xpu._C  # noqa
import pv_targeted
import pv_reduction


class Binding:
    """Bind the same target and algebra to another tested number of groups."""
    def __init__(self,module,name):
        self.name=name
        self.original=getattr(module,name)
        self.mode="original"
        self.last=None
        self.signatures={}
        self.compiled={}

    def run(self,*args,grid,warmup,**kwargs):
        assert warmup
        return self.original.run(*args,grid=grid,warmup=warmup,**kwargs)

    def __getitem__(self,grid):
        def run(*args,**kw):
            spec=tuple((str(a.dtype),str(a.device),a.data_ptr()%16) if isinstance(a,torch.Tensor)
                       else a for a in args),tuple(sorted(kw.items()))
            bind=(spec,tuple(grid))
            if self.mode=="original":
                j=self.original[grid](*args,**kw)
                if bind not in self.signatures:
                    binary=sha256(j.asm["xpubin"]).hexdigest()
                    self.signatures[bind]=binary
                    self.compiled.setdefault(spec,(j,binary))
                self.last=(self.signatures[bind],self.compiled[spec][1])
                return j
            assert bind in self.signatures
            compiled=self.compiled[spec][0]
            compiled[tuple(grid)+(1,)*(3-len(grid))](*args)
            return compiled
        return run


def candidate(frame):
    q,k,v,qs,ks=(frame[key].cuda() for key in ("q","k","v","qs","ks"))
    q=q.transpose(0,1).contiguous().transpose(0,1)
    assert k.shape[1] in (24576,32768) and q.shape==(32,8192,128)
    return q,k,v,qs,ks


def exercise(args,context,lanes,bindings,iterations,live=False):
    # 128-row groups share one physical KV head; skip some output lanes.
    heads=(torch.arange(lanes,dtype=torch.int32)+lanes)%4
    u=torch.arange(128*lanes,dtype=torch.int32).view(lanes,128)
    loc=((u*217+553)%8192)*32+heads[:,None]*8+u%8
    nvalid=128-((heads*8+torch.arange(lanes,dtype=torch.int32))%17)
    assert len(torch.unique(loc))==lanes*128
    select=torch.arange(128)[None,:]<nvalid[:,None]
    loc=torch.where(select,loc,loc[:,0,None])
    valid=torch.zeros(8192*32,dtype=torch.bool)
    valid[loc[select].long()]=True
    meta=heads,loc,nvalid
    outputs={s:torch.empty((8192,32,128),device="cuda",dtype=torch.bfloat16) for s in ("original","bound")}
    funcs={s:pv_targeted.build(*args,meta,o,bind=live and s=="bound") for s,o in outputs.items()}
    def snapshot(f):
        # The staging output includes undefined slots. Compare only initialized
        # values there, but compare the whole scratch on every earlier stage.
        capture={}
        for stage in f.stages[:2]:
            values=inspect.getclosurevars(stage).nonlocals
            for key in ("aq","steps","masks","nums","peaks","masses"):
                if key in values:
                    capture[key]=values[key]
        assert len(capture)==6
        return capture
    buffers={k:snapshot(v) for k,v in funcs.items()}
    times={k:[] for k in outputs}
    for i in range(iterations+1):
        order=("original","bound")
        for key in (order if i==0 or (i+lanes)%2==0 else order[::-1]):
            for entry in bindings:
                entry.mode=key
            outputs[key].fill_(float("nan"))
            if i==0:
                for name,b in buffers[key].items():
                    if name=="masks":
                        b[1:].fill_(float("nan"))
                    elif b.dtype==torch.int8:
                        b.fill_(17 if key=="original" else -52)
                    else:
                        b.fill_(float("nan"))
            torch.cuda.synchronize()
            t=perf_counter()
            funcs[key]()
            assert funcs[key].bound_calls[0]==(5 if live and key=="bound" else 0)
            torch.cuda.synchronize()
            times[key].append(1000*(perf_counter()-t))
        if i in (0,iterations):
            def collect(name):
                x=outputs[name].view(-1,128).cpu()
                assert torch.isnan(x[~valid]).all()
                assert torch.isfinite(x[valid]).all()
                return x[valid]
            if i==0:
                for name,b in buffers["original"].items():
                    x,y=b.cpu(),buffers["bound"][name].cpu()
                    assert torch.isfinite(x).all() and torch.equal(x,y),(name,context,lanes)
            x,y=collect("original"),collect("bound")
            assert torch.equal(x,y),(context,lanes,(x.float()-y.float()).abs().max())
    print("GRID",context,lanes,*(round(v[0],2) for v in times.values()),flush=True)
    return dict(rows=int(valid.sum()),exact=True,verified=sorted(buffers['original']),steps=iterations,
                cold_ms={k:v[0] for k,v in times.items()},warm_ms={k:median(v[1:]) for k,v in times.items()},
                hashes={b.name:b.last for b in bindings})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--iters",type=int,default=7)
    parser.add_argument("--live",action="store_true",help="Run the exact production template binder")
    parser.add_argument("--lengths",type=int,nargs="+",default=list(range(1,33)))
    opt=parser.parse_args()
    torch.set_num_threads(4)
    bindings=[]
    for module,name in [(pv_targeted,x) for x in ("gather_native","make_mask","recompute","write_native")]+[(pv_reduction,"merge_weighted")]:
        b=Binding(module,name)
        setattr(module,name,b)
        bindings.append(b)
    out=dict(live=opt.live,board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],samples={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for index in (96,191):
            frame=torch.load(opt.dir/f"tail-layer-{index}.pt",map_location="cpu",weights_only=True)
            tensors=candidate(frame)
            t=tensors[1].shape[1]
            grid=out["samples"][str(t)]={}
            for k in opt.lengths:
                grid[k]=exercise(tensors,t,k,bindings,opt.iters,opt.live)
                opt.out.write_text(json.dumps(out,allow_nan=False))
