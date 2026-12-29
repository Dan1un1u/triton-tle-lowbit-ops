"""M130. Group FP32 activation or weight scaling without changing rounding order.

The two pointwise scales multiply in the same order as in S296. Explicit
FMA with zero invites the compiler to form double-lane operations. Mode 4
pairs the physical registers directly as a control for pack/unpack cost.
The W8A8 dot products and every intermediate BF16 round remain mandatory.
"""
import torch
import triton
import triton.language as tl
from ffn_round import _bf,_inv
from ffn_quarter_dw import _multiply


@triton.jit
def _join32(a,b):
    x=a.to(tl.uint32,bitcast=True).to(tl.uint64)
    y=b.to(tl.uint32,bitcast=True).to(tl.uint64)
    return x|(y<<32)


@triton.jit
def _two_mul(x,y):
    return tl.inline_asm_elementwise("v_pk_mul_f32 $0, $1, $2",
                  constraints="=v,v,v",args=[x,y],dtype=tl.uint64,is_pure=True,pack=1)


@triton.jit
def _restore(A,S,W,M:tl.constexpr,N:tl.constexpr,Z:tl.constexpr):
    t=A.to(tl.float32)
    if Z==0:
        return t*S[:,None]*W[None,:]
    elif Z==1:
        return tl.fma(tl.fma(t,S[:,None],-0.),W[None,:],-0.)
    elif Z==2:
        return tl.fma(t*S[:,None],W[None,:],-0.)
    elif Z==3:
        return tl.fma(t,S[:,None],-0.)*W[None,:]
    else:
        tl.static_assert(Z==4)
        lo,hi=tl.split(tl.reshape(t,(M,N//2,2)))
        x=_two_mul(_join32(lo,hi),_join32(S,S)[:,None])
        a,b=tl.split(tl.reshape(W,(N//2,2)))
        z=_two_mul(x,_join32(a,b)[None,:])
        v=(z.to(tl.uint32)).to(tl.float32,bitcast=True)
        w=((z>>32).to(tl.uint32)).to(tl.float32,bitcast=True)
        return tl.reshape(tl.join(v,w),(M,N))


@triton.jit
def _publish(Y,A,S,weight,row,first,valid,M:tl.constexpr,N:tl.constexpr,Z:tl.constexpr):
    if N==64:
        c=first+tl.arange(0,64)
        v=_bf(_restore(A,S,weight,M,N,Z),True)
        tl.store(Y+row[:,None]*2048+c[None,:],v,valid[:,None])
    else:
        x,y=tl.split(tl.trans(tl.reshape(A,(M,2,N//2)),(0,2,1)))
        lo,hi=tl.split(tl.trans(tl.reshape(weight,(2,N//2)),(1,0)))
        _publish(Y,x,S,lo,row,first,valid,M,N//2,Z)
        _publish(Y,y,S,hi,row,first+N//2,valid,M,N//2,Z)


@triton.jit
def _post(X,W,S,U,Y,t,j,M:tl.constexpr,Z:tl.constexpr):
    a,s,row,e,valid=_multiply(X,W,S,t,j,M,16,64)
    w=tl.load(U+e*2048+j*256+tl.arange(0,256))
    _publish(Y,a,s,w,row,j*256,valid,M,256,Z)


@triton.jit
def _store4_pair(X,W,S,U,Packet,Y,Z:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//8)
    j=pid%8
    if (t>>23)>64:
        _post(X,W,S,U,Y,t,j,128,Z)
    elif (t>>23)>32:
        _post(X,W,S,U,Y,t,j,64,Z)
    elif t>0:
        _post(X,W,S,U,Y,t,j,32,Z)


@triton.jit
def _swiglu(X,W,S,U,O,Y,t,j,M:tl.constexpr,Z:tl.constexpr):
    row=(t&65535)+tl.arange(0,M)
    e=(t>>16)&127
    valid=tl.arange(0,M)<(t>>23)
    ix=tl.load(O+row,valid,0).to(tl.int32)//8
    col=j*256+tl.arange(0,256)
    k=tl.arange(0,64)
    x=X+ix[:,None]*2112+k[None,:]
    w=W+e*1536*2048+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
    a=tl.zeros((M,256),tl.int32)
    for p in range(0,2048,64):
        a=tl.dot(tl.load(x+p),tl.load(w+p*16),a,out_dtype=tl.int32)
    sx=tl.load(S+ix)
    sw=tl.load(U+e*1536+col)
    v=_bf(_restore(a,sx,sw,M,256,Z),True).to(tl.float32)
    gate,up=tl.split(tl.trans(tl.reshape(v,(M,2,128)),(0,2,1)))
    y=_bf(gate*up*_inv(gate,S,8),True)
    tl.store(Y+row[:,None]*768+j*128+tl.arange(0,128)[None,:],y,valid[:,None])


@triton.jit
def _gate_mul(X,W,S,U,O,Packet,Y,Z:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//6)
    j=pid%6
    if (t>>23)>64:
        _swiglu(X,W,S,U,O,Y,t,j,128,Z)
    elif (t>>23)>32:
        _swiglu(X,W,S,U,O,Y,t,j,64,Z)
    elif t>0:
        _swiglu(X,W,S,U,O,Y,t,j,32,Z)


def gate(d,packet,z,ptr=None):
    assert d["x"].stride()==(2112,1)
    y=d["x"].new_empty((65536,768),dtype=torch.bfloat16)
    k=_gate_mul[(639*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],packet,y,z,
                           num_warps=8,num_stages=2,enable_fp_fusion=False)
    if ptr is not None: ptr["gate"]=k
    return y


def down(c,w,s,u,packet,z,ptr=None):
    assert w._ffn_panel_mode==60
    y=c.new_empty((65536,2048),dtype=torch.bfloat16)
    k=_store4_pair[(639*8,)](c,w,s,u,packet,y,z,num_warps=8,num_stages=2,
                                  sched_latency="mmac5-ds10",enable_fp_fusion=False)
    if ptr is not None: ptr["down"]=k
    return y
