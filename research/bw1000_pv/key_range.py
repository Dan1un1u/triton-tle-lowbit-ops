"""B256. Sensitivity of the QK epilogue to shared K steps.
Use only codes and scales actually available to the Prefill consumer.
All downstream computation stays FP32 here to isolate the change in K.
This is a sampled algorithm diagnostic. It cannot certify a kernel.
"""
import argparse
import json
from pathlib import Path

import torch
from live_reference import digest, unpack
from survey import score_block


def block_codes(k, ks, width, refine=False):
    # Physical KV, including Decode, is never changed. Fit only contiguous
    # complete blocks. The edge reuses the original per-token physical codes.
    f=(k.float()*ks[...,None]).transpose(0,1).contiguous()
    x=f.view(4,-1,width,128)
    s=x.abs().amax((2,3),keepdim=True).clamp_min(1.e-20)/127.
    def quant(z):
        return (x/z).round().clamp(-127.,127.)
    if refine:
        # Two coordinate-descent steps. The cost is deliberately not hidden
        # inside timing for any deployed method.
        for _ in range(2):
            w=quant(s)
            d=w.square().sum((2,3),keepdim=True)
            least=(x*w).sum((2,3),keepdim=True)/d.clamp_min(1.)
            s=torch.where(d>0,least.clamp_min(1.e-20),s)
    codes=quant(s).to(torch.int8).reshape_as(f).transpose(0,1).contiguous()
    scales=s.expand(-1,-1,width,-1).reshape(4,-1).T.contiguous()
    return codes,scales


def test(q,qs,k,ks,v,vs,idx):
    n=k.shape[0]
    assert n==32768
    z=score_block(q,qs,k,ks,idx)
    # One row per complete tile. Keep the same protected prefix and the
    # last two panels in the physical contract. No posterior selection.
    col=torch.arange(n,device=k.device)
    stop=(n-8192+((idx//128)+1)*128-256).repeat_interleave(8)
    eligible=(col>=256)&(col[None,:]<stop[:,None])
    valid=eligible[None,:,:]
    values=(v.float()*vs[...,None]).transpose(0,1).contiguous()
    def attend(y):
        p=torch.exp2(y-y.amax(-1,keepdim=True))
        out=torch.bmm(p,values)/p.sum(-1,keepdim=True)
        return out.reshape(4,-1,8,128).transpose(0,1).reshape(-1,32,128)
    base=attend(z)
    def norms(y):
        return (y*y).sum((0,2))
    floor=norms(base).clamp_min(1.e-30)
    rows={}
    for width in (4,16,128):
        for fit in (False,True):
            codes,step=block_codes(k,ks,width,fit)
            y=score_block(q,qs,codes,step,idx)
            trial=attend(torch.where(valid,y,z))
            err=norms(trial-base)
            assert torch.isfinite(err).all()
            rows[("least" if fit else "max")+str(width)]=dict(
                full=float((err.sum()/floor.sum()).sqrt()),
                heads=(err/floor).sqrt().tolist())
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--layers",nargs="+",type=int,default=list(range(48)))
    a=ap.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    root=Path("/cases")
    j=json.loads((root/"live.json").read_bytes())
    assert j["diagnostic"] and set(a.layers)<=set(j["layers"])
    rec={(r["layer"],r["keys"]):r for r in j["records"]}
    rows=[]
    idx=torch.arange(63,8192,128,device="cuda")
    for layer in a.layers:
        seen={name:[] for name in ("k","ks","v","vs")}
        for n in (8192,16384,24576,32768):
            f=root/f"live-{layer}-{n}.pt"
            assert f.stat().st_size==rec[layer,n]["bytes"]
            x=torch.load(f,map_location="cpu",weights_only=True)
            for name,values in seen.items():
                t=x[name].cuda()
                values.append(unpack(t,name=="k") if len(name)==1 else t)
        metrics=test(x["query"].cuda(),x["scale"].cuda(),*(torch.cat(a) for a in seen.values()),idx)
        print(layer,[round(v["full"]*100,3) for v in metrics.values()],flush=True)
        rows.append(dict(layer=layer,variant=rec[layer,32768]["variant"],metrics=metrics))
    report=dict(complete=True,algorithm_only=True,keys=32768,sampled=64,start=63,stride=128,
                snapshot=digest(root/"live.json"),source_binary=j["binary"],rows=rows)
    Path("key-range.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
