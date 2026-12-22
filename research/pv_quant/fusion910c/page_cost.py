"""Offline feasibility checks on a development capture. No labels or test-set tuning.

Measure a true softmax-mass column in PV and an upper bound for a local schedule.
The latter is a diagnostic, never an instruction for the device to prune keys.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import torch
import estimate


@torch.inference_mode()
def worker(job):
    root,rank,layer,ctx,count=job
    p=root/f"pv-r{rank}"
    data=estimate.load(p/f"rows-{layer}-{ctx}.pt")
    cache=estimate.load(p/f"cache-{layer}.pt")
    idx=torch.arange(count)*8191//(count-1)
    x=data["qc"].view(8192,16,128).index_select(0,idx).float()
    sq=data["qs"].view(8192,16).index_select(0,idx).float()
    n=ctx//512
    key=torch.arange(ctx)
    positions=idx+ctx-8192
    valid=key[None,:]<=positions[:,None]
    page=torch.arange(n)[None,:]
    last=(positions//512)[:,None]
    edge=((page==0)|(page>=last))[:,:,None]
    views=[]
    lane=torch.arange(512)
    groups=((lane%128)//16)+page.T*5
    off=((5*lane+groups//8%2+2*(groups%8))%16/16-128.).half()
    unit=64 if ctx==16384 else 1024
    for i in range(16):
        def load(name):
            return cache[name][:n,i//8].permute(0,2,1,3).contiguous().reshape(ctx,128).float()
        k=load("k")
        v=load("v").view(n,512,128)
        sv=cache["sv"][i//8].float()
        qk=(x[:,i]@k.T)/unit
        if unit==1024:
            qk=qk.round().clamp(-128,127)
        a=qk.half().float()*(sq[:,i,None]*(unit/(128**.5))).half().float()
        z=a.masked_fill(~valid,-torch.inf).view(count,n,512)
        peak=z.half().amax(2,True).clamp_min(-80)
        score=torch.where(edge,z.half().float(),z)
        max_global=peak.amax(1,True)
        factors=(peak.float()-max_global.float()).exp()
        def stats(name,weights,values,den,ref):
            y=weights/den
            out=torch.bmm(y.transpose(0,1).contiguous(),values).sum(0)*sv
            err=(out-ref).square().sum().item()
            evidence[name]=err
        e=(score-(peak-5.53125).float()).half().float().exp().half().float()*factors
        mass=e.sum((1,2),keepdim=True)
        ref=torch.bmm((e/mass).transpose(0,1).contiguous(),v).sum(0)*sv
        evidence={"norm":ref.square().sum().item()}
        for window in (4,8,16,24,32):
            keep=((page==0)|(page+window>last))[:,:,None]
            mask=e*keep
            stats(f"window_{window}",mask,v,mask.sum((1,2),True),ref)
        for name,gain in (("r7",4.84375),("orbit",5.53125)):
            e=(score-(peak-gain).float()).half().float().exp().half()
            code=e.round().float().clamp(0,127) if name=="r7" else (e+off).floor().float().clamp(-128,127)+128
            p=torch.where(edge,e.float(),code)*factors
            den=(e.float()*factors).sum((1,2),True)
            stats(name+"_normal",p,v,den,ref)
            stats(name+"_rounded",p,v,p.sum((1,2),True),ref)
        views.append(evidence)
    return dict(rank=rank,layer=layer,ctx=ctx,heads=views,rows=count)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("data",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--workers",type=int,default=12)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--rows",type=int,default=128)
    ap.add_argument("--ctx",type=int,nargs="+",default=[32768])
    args=ap.parse_args()
    cfg=json.loads((args.data/"c8-result.json").read_bytes())["config"]
    assert cfg["input_token_sha256"] in (
        "4f1c0f5efdb95ad57c0fd54b853bf18b025d175384b81ef742b921714bb4511f",
        "176b65536d067fbfaaa57095d6b07e241ffd4bd492b6288e51071029039e40fd",
    )
    jobs=[(args.data,r,i,c,args.rows) for c in args.ctx for i in range(48) for r in (0,1)]
    with mp.get_context("spawn").Pool(args.workers,initializer=estimate.init,initargs=(args.threads,args.workers)) as pool:
        for row in pool.imap_unordered(worker,jobs):
            key="{ctx}-{layer}-{rank}".format(**row)
            (args.out/(key+".json")).write_text(json.dumps(row,allow_nan=False))
            print(key,flush=True)

if __name__=="__main__":
    main()
