"""Secondary sensitivity checks, keeping request order and contiguous groups.

Stage35 reports the pre-specified task-stratified, per-input analysis. This
does not pool physical devices. Re-sample entire contiguous runs of 6-order
cycles to assess serial drift within a run; it cannot remove across-process
clock or thermal effects. Positive differences mean a saving.
"""
from pathlib import Path
import argparse
import json
import numpy as np

from stage35 import TIMES, validate, stat


def summarize(rows, ref, n_draws=20000, seed=20261227):
    a, b = (np.array([[r[k+"_s"]*1000 for k in TIMES] for r in group])
            for group in (ref, rows))
    n = len(rows)
    assert n == 384 and a.shape == b.shape == (n,3) and np.all(a>0) and np.all(b>0)
    assert [r["input_hash"] for r in ref] == [r["input_hash"] for r in rows]
    rt, ct = a.mean(0), b.mean(0)
    speed = rt / ct
    before = a.reshape(-1,64,3).mean(1)
    after = b.reshape(-1,64,3).mean(1)
    result = dict(n=n,seed=seed,reps=n_draws,
                  ratio_of_means=speed.tolist(),ordered_64=(before/after).tolist(),
                  at_170=int((a[:,2]>=1.70*b[:,2]).sum()),
                  at_175=int((a[:,2]>=1.75*b[:,2]).sum()),
                  common_outputs=sum(x["output_hash"]==y["output_hash"] for x,y in zip(ref,rows)))
    for size in (12,24,48):
        rng=np.random.default_rng(seed+size)
        q=n//size
        index=rng.integers(0,q,(n_draws,q))
        rs=a.reshape(q,size,3).mean(1)[index].mean(1)
        cs=b.reshape(q,size,3).mean(1)[index].mean(1)
        result[f"blocks_of_{size}"]=dict(speedup=stat(speed,rs/cs),
                                         saved_ms=stat(rt-ct,rs-cs))
    return result


def study(folder, candidate, baselines):
    h,s=validate(folder/(candidate+".jsonl.gz"), "stage")
    z={}
    for key in baselines:
        other,r=validate(folder/(key+".jsonl.gz"), "stage")
        for k in ("gpu","torch","vllm"):
            assert h[k]==other[k]
        z[key]=summarize(s,r)
    return z


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("candidate")
    p.add_argument("references",nargs="+")
    a=p.parse_args()
    report=study(a.folder,a.candidate,a.references)
    for k,d in report.items():
        est=d["blocks_of_24"]["speedup"]
        print(k,*[round(est[t][-1],5) for t in ("mean","lo","hi")])
    a.out.write_bytes((json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
