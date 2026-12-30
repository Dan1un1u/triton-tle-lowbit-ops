"""M209. Retain INT32 to scaled FP32 to BF16 and write all 256 channels directly."""
import torch
import triton
import triton.language as tl
from ffn_gate_direct import _columns,compile_pair
from ffn_round import _bf
from ffn_scaled import _post


@triton.jit
def _back(y, mode:tl.constexpr):
    if mode == 0:
        return y
    elif mode == 1:
        return tl.reshape(tl.trans(tl.reshape(y,(128,16,4,4)),(0,1,3,2)),(128,256))
    elif mode == 2:
        return tl.reshape(tl.trans(tl.reshape(y,(128,2,2,4,4,4)),(0,1,3,5,2,4)),(128,256))
    else:
        return tl.reshape(tl.trans(tl.reshape(y,(128,2,2,4,4,4)),(0,1,5,3,2,4)),(128,256))


@triton.jit
def _linear(X,W,S,U,Y,t,j,mode:tl.constexpr):
    i=tl.arange(0,128)
    first=t&65535
    row=first+i
    valid=i<(t>>23)
    read=tl.where(valid,row,first)
    e=(t>>16)&127
    c=tl.arange(0,256)
    col=j*256+_columns(c,mode)
    k=tl.arange(0,64)
    x=X+read[:,None]*768+k[None,:]
    w=W+e*2048*768+((col//16)*12288+(col%16)*64)[None,:]+k[:,None]
    a=tl.zeros((128,256),tl.int32)
    for offset in range(0,768,64):
        a=tl.dot(tl.load(x+offset),tl.load(w+offset*16),a,out_dtype=tl.int32)
    sx=tl.load(S+read)
    scale=tl.load(U+e*2048+col)
    p=tl.fma(tl.fma(a.to(tl.float32),sx[:,None],-0.),scale[None,:],-0.)
    y=_back(_bf(p,True),mode)
    tl.store(Y+row[:,None]*2048+j*256+c[None,:],y,valid[:,None])


@triton.jit
def _direct_down(X,W,S,U,Packet,Y,mode:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//8)
    j=pid%8
    if (t>>23)>64:
        _linear(X,W,S,U,Y,t,j,mode)
    elif (t>>23)>32:
        _post(X,W,S,U,Y,t,j,64,1)
    elif t>0:
        _post(X,W,S,U,Y,t,j,32,1)


def run(c,w,s,u,packet,config,store):
    assert w._ffn_panel_mode==60 and packet.numel()==639 and packet.is_contiguous()
    mode,direct=config
    y=c.new_empty((65536,2048),dtype=torch.bfloat16)
    args=(c,w,s,u,packet,y,mode)
    base=_direct_down.warmup(*args,grid=(639*8,1,1),num_warps=8,num_stages=2,
                             sched_latency="mmac5-ds10",enable_fp_fusion=False)
    k,call=compile_pair(base,mode,True)[int(direct)]
    call(*args)
    if store is not None: store["down"]=k
    return y
