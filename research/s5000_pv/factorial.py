"""Isolate P and V with common INT8 QK, FP32 normalization, pages and hidden states.

Only a precision diagnostic. No tensor in this program times hardware FP8.
The execution contract itself is tested against reference.py, not this simulator.
"""
import argparse
from pathlib import Path
import math
import time
import json

import numpy as np
import torch

from reference import f8, encode
WIDE=(4,14,22,23,24,25)  # Mirror v_policy without importing device bindings.


def probability(q, qs, kt, ks, positions, end, phase=0.):
    # q is one batch of samples in one 480-query group. Page zero is protected.
    n=q.shape[0]
    stop=int(positions.max())//64*64+64
    scores=(q@kt[:,:stop])*ks[:stop]
    hist=scores[:,64:end]
    am=torch.addcmul(torch.full_like(qs,-5.+phase),hist[:,:64].amax(-1,True),qs)
    z=torch.exp2(torch.addcmul(-am,hist,qs)).reshape(n,-1,8,8)
    assert z.isfinite().all()
    parts=z[:,:,:,:4]+z[:,:,:,4:]
    parts=parts[:,:,:,:2]+parts[:,:,:,2:]
    peak=(parts[:,:,:,0]+parts[:,:,:,1]).amax(2).numpy()
    # Rebase on the sum guard, not on each page's maximum. Powers of two let us
    # move previous page rescalings after quantization without a second QK.
    shifts=np.zeros(peak.shape,dtype=np.int32)
    prev=np.zeros(n,dtype=np.int32)
    exps=np.frexp(peak)[1]-6
    for j in range(peak.shape[1]):
        prev=np.where(peak[:,j]>np.ldexp(np.float32(448),prev),exps[:,j],prev)
        shifts[:,j]=prev
    s=torch.from_numpy(shifts).float()
    p=(z.view(n,-1,64)*torch.exp2(-s)[:,:,None]).reshape(n,-1)
    assert p.max()<=448.01
    weights=torch.exp2(s-s[:,-1:]-8)
    def norm(x):
        return (x.reshape(n,-1,64)*weights[:,:,None]).reshape(n,-1)
    a=am+s[:,-1:]+8
    p16=norm(p.half().float())
    p8=norm(f8(p))
    raw=norm(p)
    # Float part includes page 0 plus a masked causal suffix. Maintain the
    # original per-page FP16 rounding BEFORE the future-page rescaling.
    mask=torch.arange(stop)[None,:]>positions[:,None]
    tail=(scores*qs).masked_fill(mask,-torch.inf)
    trail=torch.cat((tail[:,:64],tail[:,end:stop]),1).view(n,-1,64)
    anc=torch.cat((a,trail.amax(2)),1).cummax(1).values
    tp=torch.exp2(trail-anc[:,1:,None])
    ts=torch.exp2(anc[:,1:]-anc[:,-1:])
    mul=torch.exp2(a-anc[:,-1:])
    vtail=(tp.half().float()*ts[:,:,None]).reshape(n,-1)
    den=raw.sum(1,True)*mul+(tp.sum(2)*ts).sum(1,True)
    return (p16*mul/den,p8*mul/den,raw*mul/den,vtail/den,stop,
            (p==0).sum(1), (s[:,1:]>s[:,:-1]).sum(1), (f8(p)==0).sum(1))


def analyze(h,n,seed,phase=0.,factor=None,center_frac=None):
    layer,ctx=h["layer"],h["context"]
    assert torch.equal(h["page_ids"],h["table"][0,:ctx//64])
    v=h["v"].reshape(ctx,4,128).float()*h["v_scale"].reshape(ctx,4,1)
    k=h["k"].reshape(ctx,4,128).float()
    sk=h["k_scale"].reshape(ctx,4)*(h["softmax_scale"]*math.log2(math.e))
    q=h["q"][-8192:].float()
    qs=h["q_scale"][-8192:].float()
    vf=factor or (16 if layer in WIDE else 1)
    frac=center_frac if center_frac is not None else float(layer!=0)
    rng=np.random.default_rng(seed)
    ids=np.sort(rng.choice(8192,n,replace=False))
    heads=[]
    for kv in range(4):
        err={}
        v0=v[:,kv].contiguous()
        center,step,_=encode(v0,True,vf,False)
        center*=frac
        v16=((v0-center)/step).half().float()
        v8=f8((v0-center)/step)
        kt=k[:,kv].contiguous().T
        for base in range(0,8192,480):
            rows=torch.as_tensor(ids[(ids>=base)&(ids<base+480)])
            if not len(rows):
                continue
            end=(base+ctx-8192)//64*64
            headslice=slice(8*kv,8*(kv+1))
            query=q[rows,headslice].reshape(-1,128)
            scales=qs[rows,headslice].reshape(-1,1)
            pos=(rows+ctx-8192).repeat_interleave(8)
            ph,pe,p,tail,stop,zeros,rebases,z8=probability(
                query,scales,kt,sk[:,kv],pos,end,phase)
            vtail=torch.cat((v16[:64],v16[end:stop]))
            a=tail@vtail
            vh,ve=v16[64:end],v8[64:end]
            # All four cells are in the same affine coordinates and share
            # exactly the same FP32 denominator, suffix and prefix.
            A=(a+ph@vh)*step+center
            B=(a+pe@vh)*step+center
            C=(a+ph@ve)*step+center
            D=(a+pe@ve)*step+center
            drift=(pe-p).sum(1,True)
            mismatch=(pe-ph).sum(1,True)
            # Only replace the history sum. The affine reconstruction still
            # uses a floating offset after division.
            renorm=(D-center)/(1.+drift)+center
            def add(key,x):
                v=x.double().reshape(len(rows),8,-1).sum((0,2))
                err[key]=err.get(key,0.)+v
            for label,delta in dict(ref=A,B=B-A,C=C-A,D=D-A,interaction=D-B-C+A,
                                    renorm=renorm-A,drift=drift,mass=mismatch*center,
                                    no_center_P=B-A+mismatch*center,
                                    lost=(p*(pe==0)).sum(1,True),
                                    concentration=p.amax(1,True),
                                    hmass=p.sum(1,True)).items():
                add(label,delta.square())
            add("BC_dot",(B-A)*(C-A))
            add("signed_mass",drift)
            add("rebases",rebases)
            add("raw_zero",zeros)
            add("fp8_zero",z8)
            add("codes",torch.full_like(zeros,p.shape[1]))
        for j in range(8):
            heads.append(dict(head=8*kv+j,**{key:float(val[j]) for key,val in err.items()}))
    sums={key:sum(hd[key] for hd in heads) for key in err}
    return dict(layer=layer,ctx=ctx,n=n,seed=seed,v_factor=vf,center_fraction=frac,
                phase=phase,heads=heads,
                l2={k:math.sqrt(sums[k]/sums['ref']) for k in
                    ('B','C','D','interaction','renorm','mass','no_center_P')},
                rms_mass=math.sqrt(sums['drift']/(n*32)),
                rms_lost=math.sqrt(sums['lost']/(n*32)),
                rebase_per_row=sums['rebases']/(n*32))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--layers',nargs='+',type=int,required=True)
    p.add_argument('--ctx',type=int,nargs='+',default=[32768,16384,24576])
    p.add_argument('--rows',type=int,default=128)
    p.add_argument('--seed',type=int,default=261227)
    p.add_argument('--phase',type=float,nargs='+',default=[0.])
    p.add_argument('--v-factor',type=int)
    p.add_argument('--center',type=float)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(4)
    with a.out.open('x') as f:
        for ctx in a.ctx:
            for layer in a.layers:
                t=time.monotonic()
                h=torch.load(f'/fixtures/prefill-kv{ctx}-layer{layer}.pt',weights_only=True,map_location='cpu')
                assert h["context"]==ctx and h["layer"]==layer
                for phase in a.phase:
                    r=analyze(h,a.rows,a.seed,phase,a.v_factor,a.center)
                    f.write(json.dumps(r,allow_nan=False)+'\n')
                    f.flush()
                    print(ctx,layer,phase,{k:round(100*x,4) for k,x in r['l2'].items()},
                          round(time.monotonic()-t,2),flush=True)


if __name__=='__main__':
    main()
