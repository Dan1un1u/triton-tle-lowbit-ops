"""M228b. Fix the rounding of g*sigmoid(g) times up independently of the encoder.

FP16 public boundary only. The cast in the original text may be selected
as a mixed precision multiply or as a rounded FP32 multiply and a cast.
Compare both with the exact same stored-scale encoder on real products.
"""
import torch
import triton
import triton.language as tl
from bench_five import paired
from ffn_boundary_ops import _part, _triple
from ffn_public_step import _factor,_fast,_public,_pair,certify
from ffn_round import _inv
from ffn_isa import inspect
from moe_replay import l2


@triton.jit
def _slice_pin(X,r,j,How:tl.constexpr):
    addr=X+r[:,None]*1536+j[None,:]
    g=tl.load(addr).to(tl.float32)
    u=tl.load(addr+768)
    if How==3:
        a=g*tl.sigmoid(g)
    else:
        a=g*_inv(g,X,8)
    if How==2:
        z=tl.inline_asm_elementwise("v_mul_f32 $0, $1, $2",constraints="=v,v,v",
                    args=[a,u.to(tl.float32)],dtype=tl.float32,is_pure=True,pack=1)
        return z.to(tl.float16).to(tl.float32)
    else:
        w=tl.inline_asm_elementwise("v_fma_mixlo_f16 $0, $1, $2, 0 op_sel_hi:[0,1,0]",
                    constraints="=v,v,v",args=[a,u.to(tl.uint16,bitcast=True).to(tl.uint32)],
                    dtype=tl.uint32,is_pure=True,pack=1)
        return w.to(tl.uint16).to(tl.float16,bitcast=True).to(tl.float32)


@triton.jit
def _fixed(X,Y,R:tl.constexpr,How:tl.constexpr,Fast:tl.constexpr,Wide:tl.constexpr):
    r=tl.program_id(0)*R+tl.arange(0,R)
    col=tl.arange(0,256)
    if Wide:
        j=tl.arange(0,512)
        a=_slice_pin(X,r,j,How)
        b=_slice_pin(X,r,col+512,How)
        p=tl.maximum(tl.max(tl.abs(a),1),tl.max(tl.abs(b),1))
    else:
        j=col
        a=_slice_pin(X,r,j,How)
        b=_slice_pin(X,r,col+512,How)
        c=_slice_pin(X,r,col+256,How)
        p=tl.max(tl.maximum(tl.maximum(tl.abs(a),tl.abs(c)),tl.abs(b)),1)
    step=p*(1./127.)
    s=tl.where(step>0.,step,1.)
    if Fast:
        m,o=_factor(p,s)
        aq=_fast(a,m,o)
        bq=_fast(b,m,o)
        if not Wide:cq=_fast(c,m,o)
    else:
        aq=_part(a,s,1./s)
        bq=_part(b,s,1./s)
        if not Wide:cq=_part(c,s,1./s)
    tl.store(Y+r[:,None]*768+j[None,:],aq.to(tl.float32)*step[:,None])
    tl.store(Y+r[:,None]*768+col[None,:]+512,bq.to(tl.float32)*step[:,None])
    if not Wide:
        tl.store(Y+r[:,None]*768+col[None,:]+256,cq.to(tl.float32)*step[:,None])


def diagnostic(d,inp,ref,fp16,n,burst):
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
    def run(key,b,w,how,fast,wide=False):
        y=torch.empty_like(target)
        opts=dict(num_warps=w,num_stages=1,enable_fp_fusion=False)
        if how: fn=_fixed[(65536//b,)](inp,y,b,how,fast,wide,**opts)
        elif wide:fn=_pair[(65536//b,)](inp,y,b,True,fast,**opts)
        elif fast: fn=_public[(65536//b,)](inp,y,b,**opts)
        else: fn=_triple[(65536//b,)](inp,d["order"],y,step,b,True,True,False,**opts)
        assert stamp.setdefault(key,fn) is fn
        return y
    def bits(y):return y.view(torch.int16)
    def diff(y,z):
        a=bits(y)!=bits(z)
        return dict(elements=int(a.sum()),rows=int(a.any(1).sum()),l2=l2(y,z),
            signed_zero=int((a & (y==0.) & (z==0.)).sum()))
    # Untimed crosses on the exact R16 layout from the first failure.
    outputs={}
    for how in range(4):
        for fast in (0,1):
            key=f"probe{how}_{fast}"
            outputs[how,fast]=run(key,16,4,how,fast)
    stats={}
    for (how,fast),y in outputs.items():
        assert torch.isfinite(y).all()
        alt=outputs[2,fast]
        direct=outputs[1,fast]
        stats[f"probe{how}_{fast}"]=dict(reference=diff(y,target),
            paired=diff(y,outputs[how,1-fast]),direct=diff(y,direct),staged=diff(y,alt),
            neither=int(((bits(y)!=bits(alt))&(bits(y)!=bits(direct))).sum()))
    del outputs,alt,direct
    print("M228b",d["call"],{k:(v["reference"]["elements"],v["paired"]["elements"],
                                   v["staged"]["elements"],v["neither"]) for k,v in stats.items()},flush=True)
    tasks={"vendor":fp16}
    for r,w,wide in ((16,4,False),(4,1,False),(8,4,False),(4,4,True),(8,4,True)):
        for fast in (False,True):
            key=("shared" if fast else "old")+("_wide" if wide else "")+f"_r{r}w{w}"
            tasks[key]=lambda k=key,t=r,ww=w,a=fast,b=wide:run(k,t,ww,1,a,b)
    outcomes={}
    def check(k,y):
        assert y.shape==target.shape and y.dtype==target.dtype and torch.isfinite(y).all()
        if k=="vendor":return None
        diagnostics=diff(y,target)
        if diagnostics["elements"]:print("M228b rejected",k,diagnostics,flush=True)
        assert diagnostics["elements"]==0,k
        result=l2(y,restored)
        assert result<.01
        return result
    for k,f in tasks.items():outcomes[k]=check(k,f())
    times,out=paired(tasks,rounds=n,burst=burst)
    assert {k:check(k,y) for k,y in out.items()}==outcomes
    print("M228b timing",d["call"],times["median_us"],flush=True)
    return dict(lanes=True,bytes=(inp.numel()+target.numel())*2,timing=times,rounding=stats,
                code={k:inspect(v) for k,v in stamp.items()},l2=outcomes,bitwise=True,domain=domain)
