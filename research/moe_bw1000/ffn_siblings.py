"""M102. Give both sibling projections a common MMAC owner before the epilogue.
The same expert row, activation, weight panels, scales and two BF16 roundings
are used throughout. No independent quantizer or extra weight is introduced.
"""
import torch
import triton
import triton.language as tl
from ffn_round import _bf,_inv
from ffn_compare import probes


@triton.jit
def _pair(X,W,S,U,O,Y,t,j,R:tl.constexpr,MODE:tl.constexpr,STRIDE:tl.constexpr):
    n=t>>23
    e=(t>>16)&127
    r=tl.arange(0,R)
    row=(t&65535)+r
    ix=tl.load(O+row,r<n,0).to(tl.int32)//8
    k=tl.arange(0,64)
    b=tl.arange(0,128)
    x=X+ix[:,None]*STRIDE+k[None,:]
    wbase=W+(e*1536+j*256)*2048
    scale=U+(e*1536+j*256)
    if MODE==1 or MODE==2:
        w=wbase+((b//16)*32768+(b%16)*64)[None,:]+k[:,None]
        g=tl.zeros((R,128),tl.int32)
        u=tl.zeros((R,128),tl.int32)
        for p in range(0,2048,64):
            act=tl.load(x+p)
            wg=tl.load(w+p*16)
            if MODE==1:
                wu=tl.load(w+p*16+128*2048)
            g=tl.dot(act,wg,g,out_dtype=tl.int32)
            if MODE==2:
                wu=tl.load(w+p*16+128*2048)
            u=tl.dot(act,wu,u,out_dtype=tl.int32)
        sx=tl.load(S+ix)
        gate=_bf(g.to(tl.float32)*sx[:,None]*tl.load(scale+b)[None,:],True).to(tl.float32)
        up=_bf(u.to(tl.float32)*sx[:,None]*tl.load(scale+128+b)[None,:],True).to(tl.float32)
    else:
        c=tl.arange(0,256)
        if MODE==3:
            col=c//2+(c%2)*128
        elif MODE==4:
            col=c//32*16+(c//16%2)*128+c%16
        else:
            col=c
        w=wbase+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
        a=tl.zeros((R,256),tl.int32)
        for p in range(0,2048,64):
            a=tl.dot(tl.load(x+p),tl.load(w+p*16),a,out_dtype=tl.int32)
        sx=tl.load(S+ix)
        sw=tl.load(scale+col)
        v=_bf(a.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
        if MODE==3:
            gate,up=tl.split(tl.reshape(v,(R,128,2)))
        elif MODE==4:
            paired=tl.trans(tl.reshape(v,(R,8,2,16)),(0,1,3,2))
            gate,up=tl.split(tl.reshape(paired,(R,128,2)))
        else:
            gate,up=tl.split(tl.trans(tl.reshape(v,(R,2,128)),(0,2,1)))
    y=_bf(gate*up*_inv(gate,S,8),True)
    tl.store(Y+row[:,None]*768+(j*128+b)[None,:],y,r[:,None]<n)


@triton.jit
def _gate(X,W,S,U,O,Packet,Y,MODE:tl.constexpr,STRIDE:tl.constexpr):
    i=tl.program_id(0)
    t=tl.load(Packet+i//6)
    n=t>>23
    if n>64:
        _pair(X,W,S,U,O,Y,t,i%6,128,MODE,STRIDE)
    elif n>32:
        _pair(X,W,S,U,O,Y,t,i%6,64,MODE,STRIDE)
    elif n>0:
        _pair(X,W,S,U,O,Y,t,i%6,32,MODE,STRIDE)


def run(d,packet,mode,ptr):
    y=d["x"].new_empty((65536,768),dtype=torch.bfloat16)
    h=_gate[(639*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],packet,y,
                      mode,d["x"].stride(0),num_warps=8,num_stages=2,enable_fp_fusion=False)
    if ptr is not None: ptr["gate"]=h
    return y


def study(paths,r,args,load,oracle,check):
    names=["shared_base","two_acc","two_late","zip_lane","zip_mmac"]
    r.update(orders=names)
    changes={name:lambda d,m,c,s,ptr,key=i:run(d,m[2],key,ptr) for i,name in enumerate(names)}
    probes(paths,r,args,load,oracle,check,changes,True,"siblings")
