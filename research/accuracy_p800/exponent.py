"""CPU-only isolation of scale rounding and exponent interpolation on actual QK.

The candidate is a counterfactual softmax island before the production repair
and P127 policy. No score or device speed is inferred from this program.
"""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"benchmarks/kunlun_p800/harness"))
from pv_rounding import fast_weights


@lru_cache(maxsize=4)
def lut(origin, sign):
    # Same product and coefficient rounding as the handoff EW16 oracle.
    grid = sign*torch.arange(1024, dtype=torch.float64)/32. + origin
    samples = grid.exp().clamp_max(65504.).half()
    codes = torch.arange(65536, dtype=torch.int32).short().view(torch.half)
    index = (codes.float()*32.).nan_to_num().clamp_(0.,1023.)
    slot = index.long()
    frac = index-slot
    a = (1.-frac).clamp_max(1.-2.**-11).half()
    b = frac.clamp_max(1.-2.**-11).half()
    return a*samples[slot] + b*samples[(slot+1).clamp_max(1023)]


def norm(x):
    return x.float().square().sum().item()


def test(path, stride):
    st = torch.load(path, weights_only=True, map_location="cpu")
    q,k,v,qs,ks = (st[key] for key in ("q","k","v","qs","ks"))
    assert q.shape == (32,8192,128) and k.shape == (4,32768,128)
    assert q.dtype == k.dtype == torch.int8 and 16 % stride == 0
    center = st["center"].float().flatten()
    perm = st["inverse"].long().view(512,512)
    cols = torch.arange(32768)[None,:]
    result = defaultdict(lambda: defaultdict(float))
    total = 0
    for h in range(4):
        vv = v[h].half().float()
        r = torch.arange(8)[:,None]*64+torch.tensor([0,17,42,63])
        row = r.flatten()
        heads = h*8+row//64
        g = float(st["factors"][h])
        for block in range(0,16,stride):
            bank = (block * 5 + h * 3) % 8
            first = block*512 + bank*64
            slot = (block*4+h)*8+bank
            query = first+row%64
            idx = perm[slot,row]
            ctr = center[idx,None]
            raw = torch._int_mm(q[heads,query].contiguous(), k[h].T).float()
            sq, sk = qs[heads,query][:,None].float(), ks[h][None,:].float()
            original = raw*sq*sk
            store = (raw/160000.).half().float() * 160000.
            product = (raw/160000.).half().mul_((sq*160000.).half()).mul_(sk.half())
            visible = cols <= 24576 + query[:,None]
            causal = cols >= 24576 + block*512
            offset = torch.where(causal, ctr + math.log(g), ctr)
            gain = torch.where(causal, g, 1.)
            p0 = torch.softmax(original.masked_fill(~visible,-torch.inf),1)
            out = p0@vv
            total += len(row)
            def report(label, matrix, mass=None, increased=None):
                z = result[label]
                if mass is None:
                    mass = matrix.sum(1,keepdim=True)
                valid = (mass.isfinite() & (mass>0)).flatten()
                z["invalid"] += int((~valid).sum())
                if increased is not None:
                    z["saturated_rows"] += int(increased.any(1).sum())
                p = matrix[valid]/mass[valid]
                y = p@vv
                z["y_norm2"] += norm(out[valid])
                z["y_error2"] += norm(y - out[valid])
                z["p_error2"] += norm(p-p0[valid])
                z["p_norm2"] += norm(p0[valid])
                z["y_bf_error2"] += norm(y.bfloat16().float()-out[valid].bfloat16().float())
                z["max_row_tv"] = max(float(z["max_row_tv"]),
                                       float((p-p0[valid]).abs().sum(1).max())*.5 if valid.any() else 0.)
                z["lost_mass"] += float(p0[valid][p==0].sum())
                z["rows"] += valid.sum().item()

            for key, x in (("store", store*sq*sk), ("scale", product.float())):
                s = x.masked_fill(~visible,-torch.inf)
                report(key, torch.softmax(s,1))
            direct = (product.float() - offset).exp().clamp_max(65504.).half()
            report("round_P", direct.masked_fill_(~visible,0.).float()*gain)
            for tag,base,sign in (("live",-20.8125,1),("shift",-17.34375,1),("reverse",11.15625,-1)):
                x = (product*sign)-((offset+base)*sign).half()
                e = lut(base,sign)[x.view(torch.int16).int()].masked_fill_(~visible,0.).float()
                if tag == "live":
                    assert torch.equal(e, fast_weights(raw,sq,sk,ctr,causal,math.log(g),visible))
                report(tag,e*gain,increased=e>=64000.)
    stats = {}
    for label,row in result.items():
        stats[label] = dict(invalid=int(row["invalid"]), peak_rows=int(row["saturated_rows"]),
                            mean_missing_mass=row["lost_mass"]/max(1.,row["rows"]),
                            tv_max=row["max_row_tv"])
        for p in ("p","y","y_bf"):
            stats[label][p+"_l2"] = math.sqrt(row[p+"_error2"]/row[p[0]+"_norm2"])
    return dict(name=path.name, rows=total, reference="INT8 dot, FP32 scales/exp and PV on stored V",
                stride=stride, before_repair=True, metrics=stats)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("out",type=Path)
    a.add_argument("files",type=Path,nargs="+")
    a.add_argument("--stride",type=int,default=1)
    args = a.parse_args()
    assert not args.out.exists()
    rows = []
    for path in args.files:
        row = test(path,args.stride)
        rows.append(row)
        print(row["name"],row["rows"],{x:round(m["y_l2"],6) for x,m in row["metrics"].items()},flush=True)
    args.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
