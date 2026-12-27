"""Single-request router ablations. Preserve TopK order and normalization contract."""
import torch
import triton
import triton.language as tl


@triton.jit
def _normalize_8(src,dst,ORDER:tl.constexpr):
    i=tl.arange(0,8)
    x=tl.load(src+i)
    if ORDER==0:
        z=tl.sum(x,0)
    elif ORDER==1:
        z=tl.load(src)
        for j in tl.static_range(1,8):
            z=z+tl.load(src+j)
    else:
        a=tl.load(src)+tl.load(src+4)
        b=tl.load(src+1)+tl.load(src+5)
        c=tl.load(src+2)+tl.load(src+6)
        d=tl.load(src+3)+tl.load(src+7)
        z=(a+c)+(b+d)
    tl.store(dst+i,x/z)


@triton.jit
def _top_logits(scores,weights,indices,SOFTMAX:tl.constexpr):
    cols=tl.arange(0,128)
    val=tl.load(scores+cols).to(tl.float32)
    x=tl.exp(val-tl.max(val,0))
    if SOFTMAX:
        x=x/tl.sum(x,0)
    out=tl.arange(0,8)
    vals=tl.full((8,),0.,tl.float32)
    ids=tl.full((8,),0,tl.int32)
    for j in tl.static_range(8):
        maximum,index=tl.max(x,0,return_indices=True,return_indices_tie_break_left=True)
        vals=tl.where(out==j,maximum,vals)
        ids=tl.where(out==j,index,ids)
        x=tl.where(cols==index,-1.0,x)
    tl.store(weights+out,vals/tl.sum(vals,0))
    tl.store(indices+out,ids)


def normalize(w,order=0):
    y=torch.empty_like(w)
    _normalize_8[(1,)](w,y,order,num_warps=1,enable_fp_fusion=False)
    return y


def direct(scores,softmax=False):
    w=torch.empty((1,8),device=scores.device,dtype=torch.float32)
    ids=torch.empty_like(w,dtype=torch.int32)
    _top_logits[(1,)](scores,w,ids,softmax,num_warps=1,enable_fp_fusion=False)
    return w,ids
