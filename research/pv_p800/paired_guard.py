"""Physical permutation, adversarial boundary tests, and device graph cost."""
import json
from pathlib import Path
import torch
from probe_history import measure, full
from vector_guard_raw import run_head_guard


def check(gen,variant):
    shape=(512,512)
    lower=.05/16
    perm=(torch.stack([torch.randperm(8,generator=gen) for _ in range(4)])+
          8*torch.arange(4)[:,None]).flatten()
    forward=torch.arange(262144).reshape(16,4,8,8,64).transpose(2,3).reshape(16,32,8,64)[:,perm].reshape(-1)
    dest=(torch.arange(16)[:,None]*32+perm).flatten()
    pos=torch.arange(262144,dtype=torch.int32)
    inverse=torch.empty_like(pos)
    inverse[forward]=pos
    m=torch.rand(shape,generator=gen)+1.
    p=torch.full((512,),63999.)
    if variant:
        vals=torch.tensor([float("nan"),float("inf"),-float("inf"),-1.,0.,lower/2,lower,
                           lower*1.01,63999.,64000.,64001.,1e20,1e21])
        px=torch.tensor([-1.,0.,1.,63999.,64000.,64001.,float("inf"),float("nan")])
        p=px[torch.randint(len(px),(512,),generator=gen)]
        mask=torch.rand(shape,generator=gen)<variant
        m[mask]=vals[torch.randint(len(vals),(int(mask.sum()),),generator=gen)]
    peak=~((p>=0)&(p<64000))
    a=~(m>=lower)
    b=peak[:,None]&(m>=64000.)
    c=~((m>0.)&(m<1.e20))
    bits=a.any(1).int()|(b.any(1).int()<<1)|(c.any(1).int()<<2)
    for j,part in enumerate((a|b|c).reshape(512,4,128).unbind(1)):
        bits|=part.any(1).int()<<(4+j)
    reference=torch.empty(512,dtype=torch.int32)
    reference[dest]=bits
    mass,idx,p,inv=(t.cuda() for t in (m,forward,p,inverse))
    out=torch.full((512,),-7,dtype=torch.int32,device=mass.device)
    ops=dict(vector=lambda:run_head_guard(mass,idx,p,out,lower),
             reductions=lambda:full.head_guard[(512,)](mass,p,idx,out,lower,enable_fp_fusion=False),
             inverse=lambda:full.compact_guard[(32,16)](mass,inv,p,out,1,0,lower,enable_fp_fusion=False))
    bad={}
    for key,op in ops.items():
        out.fill_(-7)
        op()
        y=out.cpu()
        bad[key]=dict(neq=int((y!=reference).sum()),unwritten=int((y==-7).sum()))
    print("guard",variant,bad,flush=True)
    return dict(rate=variant,differences=bad,times=measure(ops),count=reference.numel())


if __name__=="__main__":
    rng=torch.Generator().manual_seed(17121)
    with torch.cuda.stream(torch.cuda.Stream()):
        data=[check(rng,f) for f in (0.,1.e-4,.002,.05,.9)]
    Path("guard-ab.json").write_text(json.dumps(data,allow_nan=False)+"\n")
    assert all(x["differences"]["vector"]["neq"]==0 for x in data)
