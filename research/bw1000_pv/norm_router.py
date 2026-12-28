"""D254. Measure whether parallel row replicas can hide the BF16 Router.
A microbenchmark only. Any changes to ranked logits require separate gating.
"""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from bench_five import paired
from norm_probe import samples
from o_replay import fingerprint
from portable.rmsnorm import rmsnorm_bf16


@triton.jit
def _route_norm(X, R, Gamma, W, Y, Updated, Code, Scale, Logit,
                GROUP: tl.constexpr, SEPARATE: tl.constexpr):
    pid = tl.program_id(0)
    i = tl.arange(0,2048)
    y = tl.load(X+i).to(tl.float32)+tl.load(R+i).to(tl.float32)
    g = tl.load(Gamma+i).to(tl.float32)
    inv = tl.rsqrt(tl.sum(y*y,0)*(1./2048) + 1.e-6)
    u = (y * inv).to(tl.bfloat16)
    bf = (u.to(tl.float32) * g).to(tl.bfloat16)
    f = bf.to(tl.float32)
    if pid==0:
        tl.store(Updated+i, y.to(tl.bfloat16))
        tl.store(Y+i,bf)
        a = tl.max(tl.abs(f),0)
        ratio = f * (127. / tl.where(a>0.,a,1.))
        ratio = tl.maximum(-127.,tl.minimum(127.,ratio))
        c = ((ratio + 12582912.).to(tl.int32,bitcast=True) - 0x4b400000).to(tl.int8)
        tl.store(Code+i,c)
        tl.store(Scale,a*(1./127.))
    if (pid>0) | (not SEPARATE):
        for j in tl.static_range(0,GROUP):
            col = (pid-1)*GROUP+j if SEPARATE else pid*GROUP+j
            w = tl.load(W + col*2048 + i).to(tl.float32)
            tl.store(Logit + col,tl.sum(w*f,0).to(tl.bfloat16))


def one(x,r,g,w,group,split,meta=None):
    if group==0:
        y,u,(c,s)=rmsnorm_bf16(x,g,1.e-6,residual=r,quantize=True)
        logits=torch.nn.functional.linear(y,w)
    else:
        y,u=torch.empty_like(x),torch.empty_like(x)
        c=torch.empty_like(x,dtype=torch.int8)
        s=torch.empty(1,dtype=torch.float32,device=x.device)
        logits=torch.empty((1,128),dtype=torch.bfloat16,device=x.device)
        h=_route_norm[(128//group+int(split),)](
            x,r,g,w,y,u,c,s,logits,group,split,num_warps=4,enable_fp_fusion=False)
        if meta is not None:
            meta.update(fingerprint(h))
    return y,u,c,s,logits


def main():
    torch.manual_seed(254)
    names={"base":(0,False),"single":(1,True),"two":(2,True),"overlap":(1,False)}
    steps=32
    data=[(*samples(1),torch.randn((128,2048),device="cuda").bfloat16()) for _ in range(steps)]
    info={k:{} for k in names}
    def run(name):
        return tuple(v for t in data for v in one(*t,*names[name]))
    for n in names:
        one(*data[0],*names[n],info[n])
    t,r=paired({k:lambda k=k:run(k) for k in names},rounds=52,burst=8)
    results={}
    for name in names:
        y,u,c,s,a=[torch.cat(r[name][i::5]) for i in range(5)]
        ref=[torch.cat(r["base"][i::5]) for i in range(5)]
        flags=[int((x!=q).sum()) for x,q in zip((y,u,c,s,a),ref,strict=True)]
        def pick(v):
            return torch.argsort(v.float(),dim=1,stable=True,descending=True)[:,:8]
        different=int((pick(a)!=pick(ref[4])).any(1).sum())
        assert flags[:4]==[0]*4
        results[name]=dict(changed=flags,changed_ranks=different,
            l2=float((a-ref[4].float()).norm()/ref[4].float().norm()),
            us=t["median_us"][name]/steps)
    print(results,flush=True)
    # Many distinct vectors outside the timing loop. Only rank and error
    # statistics are emitted. Never recycle these random logits in a model.
    count=4096
    w=data[0][-1]
    x,r0,g=samples(count)
    a0=torch.cat([one(x[i:i+1],r0[i:i+1],g,w,0,False)[4] for i in range(count)])
    b0=torch.cat([one(x[i:i+1],r0[i:i+1],g,w,1,True)[4] for i in range(count)])
    ref=pick(a0)
    new=pick(b0)
    stress=dict(samples=count,changed=int((a0!=b0).sum()),ranked=int((ref!=new).any(1).sum()),
                membership=int((ref.sort(1)[0]!=new.sort(1)[0]).any(1).sum()),
                relative=float((b0-a0.float()).norm()/a0.float().norm()))
    print(stress,flush=True)
    Path("norm-router.json").write_text(json.dumps(dict(complete=True,simulated=True,
        steps=steps,timing=t,stats=results,stress=stress,isa=info),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
