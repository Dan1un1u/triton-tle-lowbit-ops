"""Can a single positive multiplier per query fix cross-row P quantisation?

This is a numerical diagnostic. No XPU performance or availability of
row offsets is assumed. The bound holds for one unchanged row order, no
saturation and a single scale for each 64 by 640 panel plus arbitrary
fixed positive gains per row. It concerns lost weight, not output L2.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from redistribute import sampled_banks, N

LEVELS = 127
SCHEMES = ("normal", "probe_peak", "probe_sum", "prefix_l2", "panel_geomean",
           "full_row_mass", "panel_per_row")


def disjoint(peak, probability):
    """Find disjoint positive 2x2 rectangles, exact cross-product check.

    Rows here are panels, columns are query rows. Each column is matched
    at most once within a pair of panels. Each panel occurs only once.
    The ratio sort finds witnesses. It is not used to certify their sign.
    """
    assert peak.ndim == 2 and peak.shape == probability.shape
    assert peak.shape[0]%2 == 0 and (peak >= 0).all()
    assert torch.isfinite(peak).all() and torch.isfinite(probability).all()
    panels, n = peak.shape
    x = peak.double()
    results = []
    # Distinct pairing strategies may share witnesses, so never sum them.
    for order in (torch.arange(panels),
                  torch.arange(panels).view(2,-1).T.reshape(-1),
                  torch.arange(panels).view(2,-1).flip(1).T.reshape(-1).roll(1)):
        a,b = order[::2],order[1::2]
        left,right = x[a],x[b]
        valid = (left>0)&(right>0)
        perm = torch.where(valid,left/right.clamp_min(1.e-100),-1.).argsort(1,descending=True)
        idx = torch.arange(n//2).expand(len(a),n//2)
        count = valid.sum(1,keepdim=True)
        r,s = perm.gather(1,idx),perm.gather(1,(count-1-idx).clamp_min(0))
        # If both weaker off-diagonal entries retain a nonzero code,
        # their peaks must reach at least 1/254 of the corresponding
        # panel peak, even with re-scaled query rows.
        win = ((left.gather(1,r)*right.gather(1,s)) >
               (2*LEVELS)**2 * (left.gather(1,s)*right.gather(1,r)))
        win &= idx < count//2
        dropped = torch.minimum(probability[a].gather(1,s),probability[b].gather(1,r))
        results.append((int(win.sum()),float(dropped[win].double().sum())))
    return max(t[0] for t in results),max(t[1] for t in results)


def screen(frame,idx,banks):
    loss = {s:torch.zeros(len(N),dtype=torch.float64) for s in SCHEMES}
    dropped = {s:torch.zeros(len(N),dtype=torch.float64) for s in SCHEMES}
    counts = {s:torch.zeros(len(N),dtype=torch.int64) for s in SCHEMES}
    cert = torch.zeros((len(N),5),dtype=torch.float64)
    rows,energy = 0,0.
    ctx = frame["k"].shape[1]
    end = (ctx-8192)//384*384
    probe = torch.cat((torch.arange(64),64+torch.arange(128)*(end-1-64)//127))
    # Same positions as cohort_plan_position64, but using exact panel
    # weights for the estimate. Treat all non-baseline costs as free.
    seen = 0
    for p,x,keep,d,y,vg,real,rmass,stored,_ in sampled_banks(frame,idx,banks,key_priors=False):
        seen += 1
        peak = x.amax(2)
        assert torch.isfinite(peak).all()
        energies = y.square().sum(dtype=torch.float64)
        rows += y.shape[0]
        energy += energies.item()
        # Use double precision for the certificate, prior to output rounding.
        denom = p[keep].double().sum(1)
        probability = x[:,keep].double().sum(2)/denom[None,:]
        positive = peak[:,keep]>0
        for j,n in enumerate(N):
            pairs,min_mass = disjoint(peak[:n,keep],probability[:n])
            cert[j] += torch.tensor([positive[:n].sum(),pairs,probability[:n].sum(),
                                      min_mass,int(pairs>0)],dtype=torch.float64)
        _,codes = stored["normal"]
        observed = p[:,probe]
        norms = {
            "normal":torch.ones_like(peak[0]),
            "probe_peak":observed.amax(1),
            "probe_sum":observed.sum(1),
            "prefix_l2":x.square().sum((0,2)).sqrt(),
            "panel_geomean":peak.clamp_min(1.e-7).log().mean(0).exp(),
            "full_row_mass":p.sum(1),
        }
        for key in SCHEMES:
            if key == "panel_per_row":
                mult = LEVELS/peak.clamp_min(1.e-7)
            else:
                # Row reweighting before encoding cancels at division.
                # Fold the inverse into the *diagnostic* reconstruction.
                z = norms[key].clamp_min(1.e-7)[None,:]
                factor = LEVELS/(peak/z).amax(1,keepdim=True).clamp_min(1.e-7)
                mult = factor/z
            step = mult[:,keep,None]
            u = (x[:,keep]*step).round().clamp(0.,float(LEVELS))
            empty = (u.amax(2)==0)&positive
            dn = ((u@codes)/(step*vg)-real).cumsum(0)
            dm = (u.sum(2,keepdim=True)/step-rmass).cumsum(0)
            for j,n in enumerate(N):
                final_d = d+dm[n-1]
                assert torch.isfinite(final_d).all() and (final_d>0).all()
                diff = (dn[n-1]-y*dm[n-1])/final_d
                loss[key][j] += diff.square().sum(dtype=torch.float64)
                dropped[key][j] += probability[:n][empty[:n]].sum()
                counts[key][j] += empty[:n].sum()
    assert rows>0 and energy>0
    for key in SCHEMES[:-1]:
        assert (cert[:,1] <= counts[key]).all()
        assert (cert[:,3] <= dropped[key]+1.e-12).all()
    return dict(rows=rows,banks=seen,energy=energy,certificate=cert.tolist(),
                error={k:v.tolist() for k,v in loss.items()},
                lost_mass={k:v.tolist() for k,v in dropped.items()},
                vanished={k:v.tolist() for k,v in counts.items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=4)
    parser.add_argument("--banks",type=int,default=12)
    parser.add_argument("--layers",nargs="+",type=int,default=list(range(96,192)))
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    record=dict(banks=args.banks,counts=N,rows={})
    for idx in args.layers:
        state=torch.load(args.input/f"tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
        record["rows"][idx]=screen(state,idx,args.banks)
        args.out.write_text(json.dumps(record,allow_nan=False))
        print("P800_ROW_FREEDOM",idx,flush=True)
