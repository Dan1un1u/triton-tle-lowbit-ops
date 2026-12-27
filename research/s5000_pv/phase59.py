"""CPU-only scale-phase screening. No speed claim. Never inspect evaluation inputs.

Normal E4M3 bins repeat up to a power of two. Test four fractional shifts
of an exponent on the R51 envelope. Choose per-channel phase on 64:8192,
report the other 24K separately and include hindsight as an oracle only.
"""
import argparse
import json
from pathlib import Path

import torch

from envelope51 import choose

PHASES=4
MASS=(1,64,1024)


def statistics(centered,scale):
    assert centered.shape[1:]==scale.shape and tuple(scale.shape) in ((4,128),(128,))
    m=[]
    for j in range(PHASES):
        step=scale*(2.**(j/PHASES))
        x=centered/step
        rec=x.clamp(-448.,448.).to(torch.float8_e4m3fn).float()*step
        e=rec-centered
        m.append(torch.stack((e.square().mean(0),e.mean(0).square(),(x.abs()>448).float().sum(0))))
    return torch.stack(m)


def take(tensor,index):
    return tensor.gather(0,index[None]).squeeze(0)


def study(layer):
    f=Path("/fixtures")/f"prefill-kv32768-layer{layer}.pt"
    cache=torch.load(f,map_location="cpu",weights_only=True)
    v=cache["v"].reshape(32768,4,128).float()*cache["v_scale"].reshape(32768,4,1)
    del cache
    c,d,_,power,_=choose(v[:8192],layer==0)
    d=d*power
    train=statistics(v[64:8192]-c,d)
    test=statistics(v[8192:-64]-c,d)
    assert not train[:,2].any() and torch.isfinite(train).all() and torch.isfinite(test).all()
    choices={"r51":torch.zeros((4,128),dtype=torch.long)}
    for mass in MASS:
        choices["n"+str(mass)]=(train[:,0]+(mass-1)*train[:,1]).argmin(0)
    # This one must not be used at inference.
    choices["oracle_test_mse"]=test[:,0].argmin(0)
    def select(idx):
        out=dict(phase_hist=torch.bincount(idx.reshape(-1),minlength=PHASES).tolist())
        for key,data in (("fit",train),("future",test)):
            parts=[take(x,idx) for x in data.unbind(1)]
            out[key]=dict(error2=float(parts[0].double().sum()),mean_bias2=float(parts[1].double().sum()),
                          clips=int(parts[2].sum()))
        return out
    return dict(layer=layer,arms={k:select(v) for k,v in choices.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    results=[]
    for i in range(48):
        if i in (4,14,45):
            continue
        results.append(study(i))
        print("completed",i,flush=True)
    with args.out.open("x") as f:
        json.dump(dict(phases=PHASES,rows=results),f,allow_nan=False)
