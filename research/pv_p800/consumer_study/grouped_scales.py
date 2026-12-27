"""Contrast two DIFFERENT meanings of a G-row scale.

headG: compute 64/G row offsets once, before the loop, and run an unchanged
single 64-row PV scale per panel. panelG: fit a different set of 64/G
scales EVERY panel, which would require a different accumulator interface.
Values below are never installed on an XPU. Only CPU arithmetic is measured.
"""
from argparse import ArgumentParser
from pathlib import Path
import json
import time

from row_compensation import TRAIN,CHECK,T,choices,names,read,frame_data,contract,error_sums

WIDTHS=(32,16,8)
MODES=tuple(tag+str(n) for tag in ("head","panel") for n in WIDTHS)


def per_panel(x,mask,scale,vc,vg):
    import torch
    n=x.size(0)
    assert x.shape==(n,64,T) and 64%scale==0
    # One coefficient per contiguous group of physical rows per K panel.
    peak=x.reshape(n,64//scale,scale,T).amax((2,3)).clamp_min(1.e-7)
    amp=(127./peak).repeat_interleave(scale,dim=1)[:,:,None]
    digits=(x*amp).round().clamp(0.,127.).to(torch.int8)
    products=torch.stack([torch._int_mm(a,b) for a,b in zip(digits,vc)])
    assert products.dtype==torch.int32
    return (products[:,mask].float()/(amp[:,mask]*vg),
            digits[:,mask].float().sum(2,keepdim=True)/amp[:,mask])


def coarse_shift(learned,proxy,size):
    # Same half-log signal plus the same offline residual, averaged once
    # across adjacent physical rows *before* quantization. No future K.
    assert 64%size==0
    level=(learned+.5*proxy).view(-1,size).mean(1)
    return (level-level.min()).round().clamp(0,4).repeat_interleave(size)


def sample(state,idx,coeff,expected):
    import torch
    count=[0]*4
    energy=[0.]*4
    grid=choices((25,38)[idx//48-2])
    left=torch.tensor([i-1 for i,w in grid])
    right=torch.tensor([i-1+w for i,w in grid])
    out={name:torch.zeros((4,len(grid)),dtype=torch.float64) for name in ("flat",*MODES)}
    shift={str(n):[0]*5 for n in WIDTHS}
    checked=0
    for h,p,x,valid,v,vg,real,vc,rank,proxy,truth,_,_ in frame_data(state,idx,32):
        den=p[valid].sum(1,keepdim=True)
        y=p[valid]@v/den
        count[h]+=len(y)
        energy[h]+=float(y.square().sum(dtype=torch.double))
        unquant=x[:,valid]@real
        mass=x[:,valid].sum(2,keepdim=True)
        def add(k,product):
            v,c=product
            out[k][h]+=error_sums(den,y,v-unquant,c-mass,left,right)
        base=contract(x,valid,proxy*0,vc,vg)
        add("flat",base)
        learned=coeff[h,rank,1].float()/4.
        if not checked:
            from row_compensation import offsets
            assert torch.equal(coarse_shift(learned,proxy,1),offsets(coeff,h,rank,proxy,truth)["factor"])
            assert coarse_shift(learned,proxy,64).count_nonzero()==0
            # The endpoints must reproduce both earlier contracts exactly.
            for q,expected_pair in ((64,base),(1,contract(x,valid,proxy*0,vc,vg,True))):
                actual=per_panel(x,valid,q,vc,vg)
                assert all(torch.equal(a,b) for a,b in zip(actual,expected_pair))
            checked=1
        for n in WIDTHS:
            label=str(n)
            e=coarse_shift(learned,proxy,n)
            hist=torch.bincount(e[valid].long(),minlength=5)
            shift[label]=[a+b for a,b in zip(shift[label],hist.tolist())]
            add("head"+label,contract(x,valid,e,vc,vg))
            add("panel"+label,per_panel(x,valid,n,vc,vg))
    assert checked and expected["count"]==count
    for a,b in ((out["flat"],expected["cost"]["flat"]),(energy,expected["energy"])):
        assert torch.allclose(torch.as_tensor(a,dtype=torch.float64),
                              torch.as_tensor(b,dtype=torch.float64),rtol=1.e-6,atol=1.e-13)
    return dict(count=count,hist=shift,checked=checked,errors={name:out[name].tolist() for name in MODES})


def process(t):
    import torch
    i,root,gains,out,threads=t
    torch.set_num_threads(threads)
    first=time.monotonic()
    prev=json.loads((gains/f"gain-{i}.json").read_bytes())
    assert i==prev["idx"] and prev["banks"]==32 and prev["fit"]["trained"]==list(TRAIN)
    src=names(root)
    coeff=torch.tensor(prev["fit"]["coeff"],dtype=torch.int8)
    data={k:sample(read(src[k],i),i,coeff,prev["items"][k]) for k in TRAIN+CHECK}
    with (out/f"group-{i}.json").open("x") as f:
        json.dump(dict(idx=i,items=data),f,allow_nan=False,separators=(",",":"))
    print("GROUP_LAYER",i,round(time.monotonic()-first,1),flush=True)
    return i


def pack(folder,path):
    import numpy as np
    assert not path.exists() and path.suffix==".npz"
    s={"count":np.empty((96,10,4),np.int16),
       "hist":np.empty((96,10,len(WIDTHS),5),np.int32)}
    for b,n in enumerate((25,38)):
        costs=np.empty((48,10,len(MODES),4,len(choices(n))),np.float64)
        for j in range(48):
            a=j+b*48
            v=json.loads((folder/f"group-{96+a}.json").read_bytes())
            assert v["idx"]==a+96
            for k,domain in enumerate(TRAIN+CHECK):
                source=v["items"][domain]
                assert source["checked"]==1
                s["count"][a,k]=source["count"]
                s["hist"][a,k]=[source["hist"][str(w)] for w in WIDTHS]
                costs[j,k]=[source["errors"][name] for name in MODES]
        assert np.isfinite(costs).all() and (costs>=0.).all()
        s["cost"+str(b)]=costs
    assert (s["hist"].sum(-1)==s["count"].sum(-1)[:,:,None]).all()
    np.savez_compressed(path,**s)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("/states"))
    p.add_argument("--gains",type=Path,default=Path("gains"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--workers",type=int,choices=range(1,7),default=6)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--ids",type=int,nargs="+",default=list(range(96,192)))
    p.add_argument("--export",type=Path)
    a=p.parse_args()
    assert __debug__ and len(a.ids)==len(set(a.ids)) and all(96<=i<192 for i in a.ids)
    a.out.mkdir()
    start=time.monotonic()
    todo=[(i,a.root,a.gains,a.out,a.threads) for i in a.ids]
    if a.workers==1:
        indexes=list(map(process,todo))
    else:
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers) as pool:
            indexes=list(pool.imap_unordered(process,todo))
    assert sorted(indexes)==sorted(a.ids)
    if a.export:
        pack(a.out,a.export)
    print("GROUP_DONE",len(indexes),round(time.monotonic()-start,1),flush=True)
