"""Bound the contribution from the query's own 64-token interval.

Sampling only remote keys can miss the sharp diagonal in retrieval heads.
Additional score computation uses genuine signed INT8 dot products. This
is calibration only. The actual QK path, page visibility and fallback
thresholds are unchanged.
"""
from functools import lru_cache
import torch
import triton
import triton.language as tl


@triton.jit
def _local_peak(Q,K,QS,KS,Peak,Mask, Size:tl.constexpr, KHead:tl.constexpr, Bias:tl.constexpr,
                Mode:tl.constexpr, TokenMajor:tl.constexpr):
    pid=tl.program_id(0)
    # Physical order prior to the partial sorting is window x KV head
    # x 64-token stripe x query head x token.
    token=Size-8192+(pid//256)*512+((pid//8)%8)*64
    h=(pid//64)%4
    r=tl.arange(0,64)
    d=tl.arange(0,128)
    k=tl.load(K+h*KHead+(token+r[:,None])*128+d[None,:])
    ks=tl.load(KS+h*Size+token+r)
    base=pid*64
    row=((token+8192-Size+r)*32+(h*8+pid%8)) if TokenMajor else (base+r)
    q=tl.load(Q+row[:,None]*128+d[None,:])
    # The XPU3 dot export is in 1/160000 units. QS is already multiplied
    # by 160000 in the calling calibration path. Use the same K-major mask
    # as the grouped stable fallback and verify the diagonal separately.
    qs=tl.load(QS+base+r)
    x=tl.dot(k,tl.trans(q),out_dtype=tl.int32)
    scores=(x.to(tl.float32)*qs[None,:])*ks[:,None]
    mask=tl.load(tl.make_block_ptr(Mask,(64,64),(64,1),(0,0),(64,64),(1,0)))
    peak=tl.max(scores+mask,axis=0)
    previous=tl.load(Peak+base+r)
    tl.store(Peak+base+r,tl.maximum(previous,peak-Bias))


@lru_cache(maxsize=8)
def _visibility(device,mode):
    p=torch.arange(64)
    keep=p[:,None]==p[None,:] if mode==1 else p[:,None]<=p[None,:]
    return (~keep).float().mul_(-10000.).to(device)


def refine(q,k,qs,ks,maxima,mode,bias,*,token_major=False):
    assert mode in (1,2)
    assert q.is_contiguous() and qs.is_contiguous() and ks.is_contiguous() and maxima.is_contiguous()
    assert q.numel()==32*8192*128 and k.stride(2)==1 and k.stride(1)==128
    assert k.size(1) in (8192,16384,24576,32768)
    _local_peak[(4096,)](q,k,qs,ks,maxima,_visibility(q.device,mode),k.size(1),k.stride(0),float(bias),mode,token_major,
                        enable_fp_fusion=False,num_stages=1)
