"""Same-input, untimed scan of R44, R51 and FP16 against the frozen path.

Only active inside --joint-scan. Return the original frozen output to the
model. The 57 protected calls are already checked by Binding. Keep raw QKV
in the private scratch of this job only when the primary path exceeds 1%.
"""
from pathlib import Path

import torch

from .prefix51 import Budget


def snapshot(args,layer,base):
    q,k,v,table,seq,offsets,ctx,scale=args
    ids=table[0,:ctx//64].long()
    def save(t):
        return t.detach().to("cpu").contiguous().clone()
    obj=dict(context=ctx,layer=layer,softmax_scale=float(scale),page_capacity=k.codes.size(0),
             page_ids=save(ids),table=save(table),lengths=save(seq),offsets=save(offsets),
             q=save(q.codes),q_scale=save(q.scales))
    for name,t in (("k",k),("v",v)):
        obj[name]=save(t.codes.index_select(0,ids))
        obj[name+"_scale"]=save(t.scales.index_select(0,ids))
    base.mkdir(mode=0o700,exist_ok=False)
    with (base/f"prefill-kv{ctx}-layer{layer}.pt").open("xb") as file:
        torch.save(obj,file)


class Sharing:
    def __init__(self):
        self.saved=0

    def begin(self):
        self.meta={}
        self.results={}
        self.captures=[]

    def append(self,parent,pos,args,r44,ref):
        ctx=args[-2]
        assert parent.scan and not parent.matched and ctx>=16384
        assert pos not in parent.protect and not hasattr(parent,"budget_impl")
        fp=parent.fp_ws(args,*parent.guard_paths)
        assert fp.parts is parent.fplib
        matched=torch.empty_like(r44)
        fp.run(matched)
        del fp
        trial=Budget(args,parent.history,parent.tail,parent.name,parent.cfg["block"],parent.cfg["cols"])
        assert trial.parts is parent.libs
        trial.zero=(pos==0)
        r51=torch.empty_like(r44)
        if ctx==16384:
            assert pos not in self.meta
            trial.run(r51)
            self.meta[pos]=trial.meta.clone()
        else:
            trial.run(r51,self.meta[pos])
        del trial
        def norm(x):
            return x.float().square().sum()
        def err(x,y):
            return (x.float()-y.float()).square().sum()
        vals=torch.stack([norm(matched),err(matched,ref),err(r44,matched),
                          err(r51,matched),err(r51,ref),err(r51,r44),norm(r44)])
        self.results.setdefault(ctx,[]).append(vals)
        # The diagnostic deliberately synchronizes on the threshold.
        # Cap private captures to six; always count all outliers offline.
        if self.saved<6:
            direct=parent.scan_data[ctx][-1]
            if ((direct[0]>=1.e-4*direct[1]) | (vals[2]>=1.e-4*vals[0]) |
                (vals[4]>=1.e-4*direct[1])).item():
                name=f"joint-failure-{self.saved:02d}"
                snapshot(args,pos,Path("/results")/name)
                self.captures.append([ctx,pos,name])
                self.saved+=1

    def finish(self):
        assert len(self.meta)==45 and set(self.results)=={16384,24576,32768}
        values={}
        for ctx,items in self.results.items():
            z=torch.stack(items)
            assert z.shape==(45,7) and torch.isfinite(z).all() and (z>=0).all()
            assert (z[:,0]>0).all() and (z[:,6]>0).all()
            values[ctx]=z.cpu().tolist()
        self.meta.clear()
        self.results.clear()
        return dict(values=values,captures=self.captures)
