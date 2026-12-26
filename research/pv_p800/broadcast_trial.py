"""Reproduce a rectangular causal mask without matmul, nonlinear ops or reduction.

Operands are small signed integers with exact FP32 representations. Always
initialize the entire destination with sentinels. Preserve primary codegen
witnesses locally for each arm. There are no model or SDK inputs in the data.
"""
from pathlib import Path
from hashlib import sha256
import os
import json
import torch
import vllm_xpu._C  # noqa
import triton
import triton.language as tl
from mask_trial import record


@triton.jit
def rectangle(X,Y,Out,M:tl.constexpr,N:tl.constexpr,MODE:tl.constexpr):
    i=tl.arange(0,M)
    j=tl.arange(0,N)
    tile=tl.program_id(0)
    x=tl.load(X+i+tile*M)
    y=tl.load(Y+j+tile*N)
    if MODE==0:
        v=x[:,None]-y[None,:]
    elif MODE==1:
        v=(x[:,None]<=y[None,:]).to(tl.int32)
    elif MODE==2:
        v=(i[:,None]<=y[None,:]).to(tl.int32)
    elif MODE==3:
        v=(i[:,None]<=j[None,:]).to(tl.int32)
    elif MODE==4:
        v=(i[:,None]<=y[None,:]).to(tl.float32)
    elif MODE==5:
        v=(i[:,None]-y[None,:]).to(tl.float32)
    elif MODE==6:
        v=(x[:,None].to(tl.float32)-y[None,:].to(tl.float32))
    elif MODE==7:
        v=(i[:,None]+1)*(y[None,:]+1)
    elif MODE==8:
        v=tl.broadcast_to(y[None,:],(M,N))
    elif MODE==9:
        v=tl.broadcast_to(i[:,None],(M,N))
    elif MODE==10:
        v=(i[:,None]+j[None,:])
    else:
        v=(i[:,None]-j[None,:])
    tl.store(Out+tile*M*N+i[:,None]*N+j[None,:],v)


@triton.jit
def flattened(Y,Out,M:tl.constexpr,N:tl.constexpr):
    tile=tl.program_id(0)
    lin=tl.arange(0,M*N)
    y=tl.load(Y+tile*N+lin%N)
    tl.store(Out+tile*M*N+lin,(lin//N<=y).to(tl.float32))


def run(m,n,seq,mode,report):
    torch.manual_seed(8013)
    x=torch.arange(m,dtype=torch.int32).repeat(seq,1).contiguous()
    y=torch.randint(0,m,(seq,n),dtype=torch.int32)
    y[0]=torch.arange(n)%m
    ix=x[:,:,None]
    iy=y[:,None,:]
    if mode in (0,5,6):
        ref=ix-iy
    elif mode in (1,2,4,12):
        ref=ix<=iy
    elif mode==3:
        ref=ix<=torch.arange(n)
    elif mode==7:
        ref=(ix+1)*(iy+1)
    elif mode==8:
        ref=iy.expand(-1,m,-1)
    elif mode==9:
        ref=ix.expand(-1,-1,n)
    elif mode==10:
        ref=ix+torch.arange(n)
    elif mode==11:
        ref=ix-torch.arange(n)
    else:
        raise ValueError(mode)
    expected=ref.float()
    src=x.cuda()
    pos=y.cuda()
    buf=torch.full((seq,m,n),torch.nan,device="cuda")
    grid=(seq,)
    opts=dict(enable_fp_fusion=False,num_stages=1)
    fn=rectangle if mode<12 else flattened
    args=(src,pos,buf,m,n,mode) if mode<12 else (pos,buf,m,n)
    name=f"{m}_{n}_{mode}"
    entry=report["cases"][name]={}
    try:
        compiled=fn.warmup(*args,grid=grid,**opts)
    except Exception as exc:
        entry["error"]=type(exc).__name__
        print("BCAST_FAIL",name,entry["error"],flush=True)
        return
    entry["route"]=compiled.metadata.is_sdnn
    entry["ir"]=record(compiled,"rect-"+name)
    fn[grid](*args,**opts)
    val=buf.cpu()
    buf.fill_(torch.nan)
    fn[grid](*args,**opts)
    entry.update(n=val.numel(),written=int(torch.isfinite(val).sum()),
                 mismatched=int((val!=expected).sum()),stable=torch.equal(val,buf.cpu()),
                 operands=sha256(y.numpy().tobytes()).hexdigest())
    if torch.isfinite(val).all():
        entry.update(first=val[0,:5,:5].int().tolist(),
                     actual=sha256(val.numpy().tobytes()).hexdigest(),
                     expected=sha256(expected.numpy().tobytes()).hexdigest())
    print("BCAST",name,entry["mismatched"],entry["stable"],flush=True)


if __name__=="__main__":
    torch.set_num_threads(4)
    report=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                cases={},tiles=11)
    for m,n in [(256,128),(128,128),(64,64),(32,32),(128,256),(16,16)]:
        for mode in range(13):
            run(m,n,report["tiles"],mode,report)
            Path("broadcast.json").write_text(json.dumps(report,allow_nan=False))
