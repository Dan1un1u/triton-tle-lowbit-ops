"""Can FP16 exceptions stay structured along the K dimension?

Leave any protected V rows at their original precision. Their floats
and denominators cancel exactly in the difference from float. Score the
remaining dense INT8 products, with the same V rounding and the same
denominator codes. Position oracles see the full U of their own shared
task pair; they are not dispatch tables for the runtime.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from shared_selection import panel_rows

COUNTS=(0,64,128,256,384,512)
BUDGETS=(1,16,64,256,1024)
SCHEMES=("private","balance","mass")


def supports(degree, stats):
    # degree is [banks,panels,keys] with nonnegative max weight in each
    # column. The bank must correct every key whose entry is above the
    # clipping threshold. If V is shared by g banks, their union matters.
    assert degree.ndim==3 and degree.shape[0]==16 and degree.shape[2]==640
    for i,g in enumerate((1,2,4,8,16)):
        keys=degree.view(16//g,g,24,640).any(1).sum(2)
        stats[i]+=torch.bincount(keys.flatten(),minlength=641)


def plan(columns, normalized, k):
    assert 0<k<640 and columns.shape==normalized.shape==(16,24,640)
    order=columns.argsort(dim=2,descending=True,stable=True)
    cut=columns.gather(2,order[:,:,k:k+1])
    # Normalized by the individually attainable (k+1)-st peak.
    balance=(columns/cut.clamp_min(1.e-7)).amax(0)
    shared=balance.argsort(dim=1,descending=True,stable=True)[:,:k]
    mass=normalized.sum(0).argsort(dim=1,descending=True,stable=True)[:,:k]
    return (order[:,:,:k],shared.expand(16,-1,-1),mass.expand(16,-1,-1))


def difference(x,valid,d,y,values,vc,vg,selected):
    loss=x.clone()
    if selected is not None:
        loss.scatter_(2,selected.unsqueeze(1).expand(-1,64,-1),0.)
    mul=127./loss.amax((1,2)).clamp_min(1.e-7)
    q=(loss*mul[:,None,None]).round_().clamp_(0.,127.).to(torch.int8)
    raw=torch.stack([torch._int_mm(p,w) for p,w in zip(q,vc)])
    assert raw.dtype==torch.int32
    nr=raw.float()/(mul[:,None,None]*vg)-loss@values
    md=q.int().sum(2,keepdim=True).float()/mul[:,None,None]-loss.sum(2,keepdim=True)
    y0=y[valid]
    den=d[valid]+md[:,valid].sum(0)
    assert (den>0.).all()
    delta=(nr[:,valid].sum(0)-y0*md[:,valid].sum(0))/den
    return float(delta.square().sum(dtype=torch.double))


def screen(frame,idx):
    energy=0.
    rows=0
    error=torch.zeros((len(SCHEMES),len(COUNTS)),dtype=torch.double)
    hist=torch.zeros((len(BUDGETS),5,641),dtype=torch.long)
    for h in range(4):
        data,value,codes,gain=panel_rows(frame,idx,h,0,operands=True)
        peaks=torch.stack([x.amax(1) for x,_,_,_ in data])
        normalized=torch.stack([((x[:,ok]/d[ok]).sum(1)) for x,ok,d,_ in data])
        cap=torch.stack([x.flatten(1).topk(max(BUDGETS)+1,dim=1).values[:,BUDGETS] for x,_,_,_ in data])
        for j,t in enumerate(BUDGETS):
            mask=peaks>cap[:,:,j:j+1].clamp_min(1.e-7)
            assert (mask.sum(-1)<=t).all()
            supports(mask,hist[j])
        for args in data:
            x,keep,d,y=args
            rows+=int(keep.sum())
            energy+=float(y.square().sum(dtype=torch.double))
            error[:,0]+=difference(*args,value,codes,gain,None)
        for j,k in enumerate(COUNTS[1:],1):
            for u,groups in enumerate(plan(peaks,normalized,k)):
                for args,excluded in zip(data,groups):
                    error[u,j]+=difference(*args,value,codes,gain,excluded)
    return dict(rows=rows,energy=energy,estimates=error.tolist()),hist


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=Path("/states"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--layers",type=int,nargs="+",default=list(range(96,192)))
    p.add_argument("--threads",type=int,default=3)
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    hist=torch.zeros((len(BUDGETS),5,641),dtype=torch.long)
    start=dict(k=list(COUNTS),banks=[1,2,4,8,16],limits=list(BUDGETS),schemes=list(SCHEMES))
    doc=dict(**start,rows={},hist=hist.tolist())
    if args.out.exists():
        doc=json.loads(args.out.read_bytes())
        assert start=={k:doc[k]for k in start}
        hist=torch.tensor(doc["hist"],dtype=torch.long)
    for i in args.layers:
        path=args.input/f"tail-layer-{i}.pt"
        key=str(i)
        src=sha256(path.read_bytes()).hexdigest()
        if key in doc["rows"]:
            assert doc["rows"][key]["source"]==src
            continue
        row,counts=screen(torch.load(path,map_location="cpu",weights_only=True),i)
        hist+=counts
        doc["rows"][key]=dict(source=src,**row)
        doc["hist"]=hist.tolist()
        temp=args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(doc,allow_nan=False))
        temp.replace(args.out)
        print("K_SPLIT",i,row["rows"],[round((t/row["energy"])**.5,5) for t in row["estimates"][-1]],flush=True)


if __name__=="__main__":
    main()
