"""M226. Exact reduced encoding work at the external half SwiGLU boundary.

This module is isolated from the BF16 model path. Inputs and returned activations are FP16.
Both restored implementations perform dynamic INT8 quantization.
"""
import torch
import triton
import triton.language as tl

from ffn_boundary_ops import _slice,_part,_triple
from bench_five import paired
from moe_replay import l2
from moe_next import binary_id
import ffn_half_proof as proof


@triton.jit
def _factor(peak,s):
    exact=(s.to(tl.int32,bitcast=True)&0xfffff)==0
    down=tl.fma(s,127.,-peak)>(s*0.000003814697265625)
    off=tl.where(exact,0,tl.where(down,-4,4))
    r=tl.inline_asm_elementwise("v_rcp_f32 $0, $1",constraints="=v,v",
                               args=[s],dtype=tl.float32,is_pure=True,pack=1)
    m=(r.to(tl.int32,bitcast=True)+off).to(tl.float32,bitcast=True)
    origin=tl.where(exact,1536.,12582912.)
    return m,origin


@triton.jit
def _fast(v,m,origin):
    # The 8 special peak significands can tie away from 63.5.
    # These use a 2^-13 intermediate grid followed by ties to even.
    # For other rows the second addend is zero.
    z=tl.fma(v,m[:,None],origin[:,None])+(12582912.-origin)[:,None]
    return z.to(tl.int32,bitcast=True).to(tl.int8)


@triton.jit
def _half_word(u):
    return u.to(tl.uint16).to(tl.float16,bitcast=True).to(tl.float32)


@triton.jit
def _inspect(M,S):
    i=tl.program_id(0)*256+tl.arange(0,256)
    p=_half_word(i)
    s=p*(1./127.)
    f,o=_factor(p,tl.where(s>0.,s,1.))
    tl.store(M+i,f)
    tl.store(S+i,s)


@triton.jit
def _exhaust(Bad,R:tl.constexpr,C:tl.constexpr):
    i=tl.program_id(0)*R+tl.arange(0,R)
    k=tl.program_id(1)*C+tl.arange(0,C)
    x=_half_word(k)[None,:]
    p=_half_word(i)
    s=p*(1./127.)
    safe=tl.where(s>0.,s,1.)
    m,o=_factor(p,safe)
    y=tl.where(k[None,:]<=i[:,None],x,0.)
    a=_fast(y,m,o)!=_part(y,safe,1./safe)
    b=_fast(-y,m,o)!=_part(-y,safe,1./safe)
    tl.store(Bad+i*tl.num_programs(1)+tl.program_id(1),tl.sum(a.to(tl.int32)+b.to(tl.int32),1))


@triton.jit
def _public(Input,Y,R:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    j=tl.arange(0,256)
    pos=row[:,None]*768+j[None,:]
    a=_slice(Input,row,j)
    b=_slice(Input,row,j+256)
    c=_slice(Input,row,j+512)
    peak=tl.max(tl.maximum(tl.maximum(tl.abs(a),tl.abs(b)),tl.abs(c)),1)
    step=peak*(1./127.)
    scale=tl.where(step>0.,step,1.)
    m,o=_factor(peak,scale)
    tl.store(Y+pos,_fast(a,m,o).to(tl.float32)*step[:,None])
    tl.store(Y+pos+256,_fast(b,m,o).to(tl.float32)*step[:,None])
    tl.store(Y+pos+512,_fast(c,m,o).to(tl.float32)*step[:,None])


@triton.jit
def _pair(Input,Y,R:tl.constexpr,ALIGNED:tl.constexpr,SHARED:tl.constexpr):
    # Direct half-width and quarter-width reads. A one-row wave needs
    # 16 and 8 bytes per lane per input, instead of three separate spans.
    r=tl.program_id(0)*R+tl.arange(0,R)
    u=tl.arange(0,512)
    v=tl.arange(0,256)
    if not ALIGNED:
        u=u+256
    else:
        v=v+512
    a=_slice(Input,r,u)
    b=_slice(Input,r,v)
    peak=tl.maximum(tl.max(tl.abs(a),1),tl.max(tl.abs(b),1))
    step=peak*(1./127.)
    s=tl.where(step>0.,step,1.)
    if SHARED:
        mult,bias=_factor(peak,s)
        qa=_fast(a,mult,bias)
        qb=_fast(b,mult,bias)
    else:
        qa=_part(a,s,1./s)
        qb=_part(b,s,1./s)
    tl.store(Y+r[:,None]*768+u[None,:],qa.to(tl.float32)*step[:,None])
    tl.store(Y+r[:,None]*768+v[None,:],qb.to(tl.float32)*step[:,None])


def certify(device):
    n=31744
    word=torch.empty(n,device=device,dtype=torch.float32)
    scale=torch.empty_like(word)
    check=_inspect[(n//256,)](word,scale,num_warps=1,num_stages=1,enable_fp_fusion=False)
    assert torch.isfinite(word).all() and torch.isfinite(scale).all()
    measured=proof.check(word.view(torch.int32).tolist(),scale.view(torch.int32).tolist())
    # Only the R*C tile and per-row mismatch counters are materialized.
    bad=word.new_full((n,n//256),-1,dtype=torch.int32)
    full=_exhaust[(n//4,n//256)](bad,4,256,num_warps=4,num_stages=1,enable_fp_fusion=False)
    count=(bad!=0).sum().item()
    if count:
        print("FP16 step mismatch",count,torch.nonzero(bad)[:8].tolist(),flush=True)
    assert count==0
    return dict(math=proof.certificate(),measured=measured,mismatch=count,
                code=[binary_id(o) for o in (check,full)])


def diagnostic(d,inp,ref,fp16,n,burst,lanes=False):
    assert inp.dtype==torch.float16 and inp.is_contiguous() and inp.shape==(65536,1536)
    domain=certify(inp.device)
    gate,up=inp.float().chunk(2,dim=1)
    prod=(torch.nn.functional.silu(gate)*up).half().float()
    assert torch.isfinite(prod).all()
    step=prod.abs().amax(1,keepdim=True)*(1./127.)
    q=(prod/torch.where(step>0.,step,1.)).round().clamp(-127,127)
    restored=(q*step).half()
    del gate,up,prod,q
    target=ref()
    stamp={}
    def run(key,b,w,fast,aligned=None):
        y=torch.empty((65536,768),dtype=inp.dtype,device=inp.device)
        opts=dict(num_warps=w,num_stages=1,enable_fp_fusion=False)
        if aligned is not None:
            fn=_pair[(65536//b,)](inp,y,b,aligned,fast,**opts)
        elif fast:
            fn=_public[(65536//b,)](inp,y,b,**opts)
        else:
            fn=_triple[(65536//b,)](inp,d["order"],y,step,b,True,True,False,**opts)
        assert stamp.setdefault(key,fn) is fn
        return y
    tasks=dict(vendor=fp16)
    for r,w in ((16,4),(4,1),(8,4)):
        for mode in ("old","shared"):
            key=f"{mode}_r{r}w{w}"
            tasks[key]=lambda k=key,b=r,t=w,s=mode=="shared":run(k,b,t,s)
    if lanes:
        for layout,r,w,align in (("wide",4,4,True),("shift",4,4,False),("wide",8,4,True)):
            for mode in ("old","shared"):
                key=f"{mode}_{layout}_r{r}w{w}"
                tasks[key]=lambda k=key,b=r,t=w,s=mode=="shared",a=align:run(k,b,t,s,a)
    def check(k,y):
        assert y.shape==target.shape and y.dtype==target.dtype and torch.isfinite(y).all()
        if k=="vendor":
            return None
        assert torch.equal(y.view(torch.int16),target.view(torch.int16)),k
        result=l2(y,restored)
        assert result<.01
        return result
    before={k:check(k,f())for k,f in tasks.items()}
    times,result=paired(tasks,rounds=n,burst=burst)
    assert {k:check(k,y) for k,y in result.items()}==before
    print("M228" if lanes else "M226",d["call"],times["median_us"],flush=True)
    from ffn_isa import inspect
    return dict(lanes=lanes,bytes=(inp.numel()+target.numel())*2,timing=times,
                code={k:inspect(v) for k,v in stamp.items()},l2=before,
                bitwise=True,domain=domain)
