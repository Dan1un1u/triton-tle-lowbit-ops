"""When do row and panel gains preserve a nonzero in every required cell?

A cell is one query row by one 640-key panel. We grant arbitrary positive
real row gains, arbitrary positive shared panel gains, free restoration and
knowledge of the full input. The only constraints are the nonsaturating
peak and at least one nonzero code in each *required* positive cell.
This is a numerical study. No timing or kernel support is assumed.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

MASS=(0.,1.e-7,1.e-5,1.e-4,1.e-3,1.e-2)
CAP=math.log2(254.)
MODES=("normal","minimax","focus")
EPS=1.e-9


def cycle(edge):
    """Return primal node potentials AND a dual maximizing simple cycle.

    Length-n longest walk DP from a source connected to every vertex.
    A repeated vertex in a maximizing walk lets us verify the lower
    bound directly, even when zero support makes the graph disconnected.
    """
    n=edge.shape[0]
    assert edge.shape==(n,n) and n>0 and (edge.diagonal()==0).all()
    assert not np.isnan(edge).any() and not np.isposinf(edge).any()
    distance=np.zeros((n+1,n))
    pred=np.empty((n,n),dtype=np.int32)
    for i in range(n):
        jumps=distance[i,:,None]+edge
        pred[i]=np.argmax(jumps,axis=0)
        distance[i+1]=jumps.max(axis=0)
    slopes=((distance[n]-distance[:n])/np.arange(n,0,-1)[:,None]).min(axis=0)
    v=int(np.argmax(slopes))
    d=float(slopes[v])
    y=(distance[:n]-d*np.arange(n)[:,None]).max(axis=0)
    upper=float((edge+y[:,None]-y[None,:]).max())
    # Check all edges and a closed walk independently of the recurrence.
    visited={}
    track=[]
    for i in range(n,-1,-1):
        if v in visited:
            loop=list(reversed(track[visited[v]:]+[v]))
            break
        visited[v]=len(track)
        track.append(v)
        if i:
            v=int(pred[i-1,v])
    else:
        raise AssertionError("A length-n walk cannot have n+1 distinct vertices")
    chosen=np.array([edge[u,v] for u,v in zip(loop,loop[1:])])
    lower=float(chosen.mean())
    assert d>=-EPS and math.isfinite(upper) and abs(d-upper)<EPS and abs(d-lower)<EPS
    return y,upper,lower,loop


def fit(peak,required):
    """Array orientation is (panel, query row), using base-2 logarithms."""
    assert peak.ndim==2 and peak.shape==required.shape and required.dtype==bool
    assert np.isfinite(peak).all() and (peak>=0).all() and not (required & (peak==0)).any()
    log=np.full(peak.shape,-np.inf)
    np.log2(peak,out=log,where=peak>0)
    # All positive cells constrain the upper end. Only requested cells
    # constrain the lower end. A missing constraint has weight -infinity.
    edge=(log[:,None,:]-np.where(required,log,np.inf)[None,:,:]).max(axis=2)
    np.fill_diagonal(edge,0.)
    y,upper,lower,loop=cycle(edge)
    normalized=log+y[:,None]
    high=normalized.max(axis=0)
    a=-np.where(np.isfinite(high),high,0.)
    panel=y.copy()
    # Re-saturate at the panel maximum now that the row offsets are fixed.
    high=(log+a).max(axis=1)
    panel=np.where(np.isfinite(high),-high,panel)
    ratio=log+a[None,:]+panel[:,None]
    assert float(np.max(ratio,initial=-np.inf))<EPS
    assert np.min(ratio[required],initial=0.)>=-upper-EPS
    length=len(loop)-1
    rectangle=float(((edge+edge.T)*.5).max())
    assert -EPS<=rectangle<=upper+EPS
    return dict(upper=upper,lower=lower,cycle=loop,edge=edge,rectangle=rectangle,
                length=length,exponents=panel[:,None]+a[None,:])


def certificate(peak,required,answer):
    proof=[]
    for i,j in zip(answer["cycle"],answer["cycle"][1:]):
        possible=(peak[i]>0)&required[j]
        use=np.flatnonzero(possible)
        ratio=peak[i,use]/peak[j,use]
        r=int(use[np.argmax(ratio)])
        proof.append([i,j,r,float(peak[i,r]),float(peak[j,r])])
    return proof


def run(frame,idx,banks):
    import torch
    from redistribute import sampled_banks
    errors={m:0. for m in MODES}
    drops={m:0 for m in MODES}
    erased={m:0. for m in MODES}
    seen=[]
    rows=0
    energy=0.
    proofs={}
    for p,x,keep,d,y,vg,real,rmass,stored,_ in sampled_banks(
            frame,idx,banks,key_priors=False,integer_dots=True):
        energy+=float(y.square().sum(dtype=torch.float64))
        rows+=y.shape[0]
        z=x[:,keep]
        peak=z.amax(2).double().numpy()
        mass=z.double().sum(2).numpy()/p[keep].double().sum(1).numpy()[None,:]
        positive=peak>0.
        assert np.array_equal(positive,mass>0.)
        facts=[]
        steps={}
        for index,tau in enumerate(MASS):
            required=positive&(mass>=tau)
            sol=fit(peak,required)
            lo,hi=sol["lower"],sol["upper"]
            if facts:
                assert hi<=facts[-1][1]+EPS
            facts.append([lo,hi,sol["rectangle"],sol["length"]])
            if index in (0,3):
                steps["focus" if index else "minimax"]=np.exp2(sol["exponents"])*127.
            if lo>CAP+EPS:
                category="long" if sol["rectangle"]<CAP-EPS else "short"
                if category not in proofs or index>proofs[category]["index"]:
                    proofs[category]=dict(index=index,bank=len(seen),
                                          edges=certificate(peak,required,sol))
        seen.append(facts)
        _,codes=stored["normal"]
        original=(127./x.amax((1,2),keepdim=True).clamp_min(1.e-7))
        for name in MODES:
            if name=="normal":
                step=original
                scaled=z*step
            else:
                step=torch.from_numpy(steps[name])[:,:,None]
                scaled=z.double()*step
                assert scaled.max()<=127.+EPS*127.
            c=scaled.round().clamp(0,127).float()
            empty=positive & (c.amax(2).numpy()==0.)
            if name!="normal":
                t=0 if name=="minimax" else 3
                if facts[t][1]<CAP-EPS:
                    assert not (empty & (mass>=MASS[t])).any()
                if facts[t][0]>CAP+EPS:
                    assert (empty & (mass>=MASS[t])).any()
            drops[name]+=int(empty.sum())
            erased[name]+=float(mass[empty].sum())
            # Inner product bounded by 640*127*128 < 2^24 in FP32.
            # Recover the oracle row multiplier before merging other panels.
            dn=((c@codes)/(step*vg)-real).sum(0)
            dm=(c.sum(2,keepdim=True)/step-rmass).sum(0)
            assert (d+dm>0).all()
            diff=(dn-y*dm)/(d+dm)
            errors[name]+=float(diff.square().sum(dtype=torch.float64))
    assert rows and energy
    return dict(index=idx,rows=rows,energy=energy,bounds=seen,proofs=proofs,
                loss=errors,drops=drops,erased=erased)


if __name__=="__main__":
    import torch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--layers",nargs="+",type=int,default=list(range(96,192)))
    a=parser.parse_args()
    assert __debug__ and a.threads>0
    torch.set_num_threads(a.threads)
    meta=dict(method=sha256(Path(__file__).read_bytes()).hexdigest(),mass=list(MASS),banks=12,rows={})
    if a.out.exists():
        prev=json.loads(a.out.read_bytes())
        assert dict(prev,rows={})==meta
        meta=prev
    for i in a.layers:
        src=a.input/f"tail-layer-{i}.pt"
        source=sha256(src.read_bytes()).hexdigest()
        if str(i) not in meta["rows"]:
            state=torch.load(src,map_location="cpu",weights_only=True)
            result=run(state,i,12)
            result.update(source=source)
            meta["rows"][str(i)]=result
            tmp=a.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(meta,allow_nan=False,separators=(",",":")))
            tmp.replace(a.out)
        assert meta["rows"][str(i)]["source"]==source
        print("CYCLE",i,flush=True)
