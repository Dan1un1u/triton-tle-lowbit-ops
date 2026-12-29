"""M86. Mix old-row encoding CTAs with independent new Gate CTAs.
A launch boundary, never a spin lock, publishes each producer group.
"""
import torch
import triton
import triton.language as tl
from ffn_width import _body,_wide
from ffn_one_scale import _insert,crossover
import ffn_ops as ops


@triton.jit
def _partition(H,C,L,Word,tile,part,R:tl.constexpr):
    desc=tl.load(Word+tile,tile<639,0)
    n=desc>>23
    if n>part*R:
        i=part*R+tl.arange(0,R)
        c=tl.arange(0,1024)
        row=(desc&65535)+i
        src=row[:,None]*768+c[None,:]
        mask=(i[:,None]<n)&(c[None,:]<768)
        y=tl.load(H+src,mask,0.).to(tl.float32)
        step=tl.max(tl.abs(y),1)*(1./127.)
        safe=tl.where(step>0.,step,1.)
        q=_insert(y,safe,1./safe)
        tl.store(C+src,q,mask)
        tl.store(L+row,step,i<n)


@triton.jit
def _drain(H,C,L,Word,base,R:tl.constexpr):
    pid=tl.program_id(0)
    _partition(H,C,L,Word,base+pid//(128//R),pid%(128//R),R)


@triton.jit
def _blend(X,W,S,U,Perm,Word,H,C,L,base,B:tl.constexpr,R:tl.constexpr,MIX:tl.constexpr):
    pid=tl.program_id(0)
    # The last group includes a descriptor past 638. Mask every such load.
    parts:tl.constexpr=128//R
    if MIX:
        local=pid//(6+parts)
        j=pid%(6+parts)
        producer=j<6
        g=local
        c=local
        panel=j
        group=j-6
    else:
        # Equal geometry and resources, one contiguous range per activity.
        producer=pid<6*B
        g=pid//6
        panel=pid%6
        c=(pid-6*B)//parts
        group=(pid-6*B)%parts
    if producer:
        index=base+B+g
        t=tl.load(Word+index,index<639,0)
        n=t>>23
        if n>64:
            _body(X,W,S,U,Perm,H,t,panel,True,128,256,64,1,8)
        elif n>32:
            _body(X,W,S,U,Perm,H,t,panel,True,64,256,64,1,8)
        elif n>0:
            _body(X,W,S,U,Perm,H,t,panel,True,32,256,64,1,8)
    else:
        _partition(H,C,L,Word,base+c,group,R)


CASES={
    "packet":(640,16,False),
    "split":(160,16,False),
    "striped":(160,16,True),
    "stripe32":(160,32,True),
    "stripe80":(80,16,True),
}


def run(d,maps,name,proof=None,poison=False):
    if name=="tier61":
        from ffn_one_scale import direct
        return direct(d,maps,name)
    b,r,mix=CASES[name]
    assert 640%b==0
    c=torch.empty_like(d["mid"])
    s=torch.empty_like(d["scale"])
    h=torch.empty_like(c,dtype=torch.bfloat16)
    if poison:
        c.fill_(-128)
        h.fill_(float("nan"))
        s.fill_(float("nan"))
    a=d["x"],d["w"],d["xs"],d["ws"],d["order"],maps[2],h
    launch=dict(num_warps=8,num_stages=2,enable_fp_fusion=False)
    seen=[_wide[(min(b,639)*6,)](*a,True,False,64,True,**launch)]
    for base in range(0,640-b,b):
        obj=_blend[(b*(6+128//r),)](*a,c,s,base,b,r,mix,**launch)
        if proof is not None and all(obj is not previous for previous in seen): seen.append(obj)
    obj=_drain[(b*(128//r),)](h,c,s,maps[2],640-b,r,
                                num_warps=8,num_stages=1,enable_fp_fusion=False)
    if proof is not None: proof.extend([*seen,obj])
    if poison: assert torch.isfinite(h).all()
    return c,s


def study(*args):
    crossover(*args,CASES,run,"interleave")
