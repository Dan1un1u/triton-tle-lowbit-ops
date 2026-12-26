"""Check and time matrix-only sparse-tail controls on real P800 operands."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import torch
import vllm_xpu._C  # noqa: F401
from launch_sdnn import SdnnKernel
from probe_tile import err, C, D, K, N, ROWS
from redistribute import sampled_banks

WIDTHS=(32,64,96,128,192,256,384,512,640)
REPEATS=32


def inputs(idx):
    frame=torch.load(f"/states/tail-layer-{idx}.pt",map_location="cpu",weights_only=True)
    base=[]
    for i,(_,x,keep,d,y,vg,_,_,stored,_) in enumerate(
            sampled_banks(frame,idx,5,key_priors=False,integer_dots=True)):
        # Use different real, full 64x640 panels. Sort by key-column peak
        # only for this precomputed residual. Columns with no correction are
        # padded; prefixes shorter than the support are partial controls.
        j=(i*7+idx)%24
        p=x[j].T.contiguous()
        if not (torch.isfinite(p).all() and p.max()>0):
            continue
        order=p.amax(1).argsort(stable=True,descending=True)
        p=p[order]
        cap=max(float(p.flatten().topk(65).values[-1]),float(p.max())/4096.,1.e-7)
        prob=p/cap
        v=torch.zeros((K,C),dtype=torch.int8)
        v[:,:D]=stored["normal"][1][j,order].to(torch.int8)
        v[:,D]=vg
        code=(prob*127.).round().clamp_(0.,127.).to(torch.int8)
        delta=(prob-1.).clamp_min_(0.)
        assert (delta>0).sum()<=64 and not (delta[64:]>0).any()
        base.append((prob.half(),delta.half(),code,v))
        if len(base)==N:
            break
    assert len(base)==N
    return tuple(torch.stack(t) for t in zip(*base))


def measure(idx,kernel):
    p,extra,codes,v=inputs(idx)
    active=(extra>0).any(2).sum(1).tolist()
    assert max(active)>0
    full=p.transpose(1,2).float()@v.float()
    raw=torch.stack([torch._int_mm(s.T,q) for s,q in zip(codes,v)])
    assert raw.dtype==torch.int32
    low=raw.float()*(1./127.)
    corr={w:extra[:,:w].transpose(1,2).float()@v[:,:w].float() for w in WIDTHS}
    assert torch.equal(corr[64],corr[640]) or err(corr[64],corr[640])["l2"]<1.e-6
    fp,res,both,c,v8=[t.contiguous().cuda() for t in (p,extra,v.half(),codes,v)]
    out=torch.empty((N,4,2,C,32),dtype=torch.float32,device="cuda")
    clocks=torch.empty((N,),dtype=torch.int64,device="cuda")
    plans=[(0,640),(1,0)]+[(arm,w) for w in WIDTHS for arm in (2,3)]
    rows={}

    def run(arm,w):
        out.fill_(float("nan"))
        clocks.fill_(-1)
        kernel(fp if arm==0 else res,both,c,v8,out,clocks,w,arm,REPEATS,clusters=N,cores=8)
        counts=clocks.cpu().tolist()
        result=out.cpu().transpose(-1,-2).reshape(N,4,ROWS,C)
        assert min(counts)>0
        ref=full if arm==0 else low+corr[w] if arm==2 else low
        tests=[]
        for j in range(4 if arm==3 else 2):
            y=result[:,j,:,:129]
            z=corr[w] if j>=2 else ref
            assert torch.isfinite(y).all()
            tests.append(err(y,z[:,:,:129])["l2"])
        assert max(tests)<1.e-4, (idx,arm,w,tests)
        return median(counts)/REPEATS,tests

    for arm,w in plans:
        _,l2=run(arm,w)
        rows[arm,w]=dict(arm=arm,cols=w,checks=l2,cycles=[])
    for turn in range(9):
        start=(turn*7)%len(plans)
        for key in plans[start:]+plans[:start]:
            elapsed,l2=run(*key)
            assert l2==rows[key]["checks"]
            rows[key]["cycles"].append(elapsed)
    for r in rows.values():
        r["median"]=median(r["cycles"])
        print("MAC_COST",idx,r["arm"],r["cols"],r["median"],max(r["checks"]),flush=True)
    return dict(live_columns=active,records=list(rows.values()))


if __name__=="__main__":
    torch.set_num_threads(3)
    k=SdnnKernel("pv_exceptions","pv_exceptions.xpubin")
    trace=dict(sha256=hashlib.sha256(k.blob).hexdigest(),panels=N,repeats=REPEATS,
             board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
             sources={},results={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in (144,191):
            trace["sources"][idx]=hashlib.sha256(Path(f"/states/tail-layer-{idx}.pt").read_bytes()).hexdigest()
            trace["results"][idx]=measure(idx,k)
            Path("exception-clocks.json").write_text(json.dumps(trace,allow_nan=False))
