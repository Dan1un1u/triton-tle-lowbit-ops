"""M95. Co-design the resident 64-K weight stripe with 256-column Gate.
Hold the 8-wave occupancy, short rows, activations and numerics constant.
"""
import time
import torch
import triton
import triton.language as tl

import gate_panel
from ffn_round import _inv,_bf
from ffn_compare import probes


@triton.jit
def _panel_dot(X,W,S,U,O,Y,t,j,M:tl.constexpr,P:tl.constexpr,K:tl.constexpr,FIX:tl.constexpr):
    n=t>>23
    e=(t>>16)&127
    r=tl.arange(0,M)
    row=(t&65535)+r
    col=j*256+tl.arange(0,256)
    h=tl.arange(0,64)
    token=tl.load(O+row,r<n,0).to(tl.int32)//8
    x=X+token[:,None]*2048+h[None,:]
    w=W+e*1536*2048+((col//P)*(P*2048)+(col%P)*K)[None,:]+h[:,None]
    a=tl.zeros((M,256),tl.int32)
    for p in range(0,2048,64):
        if K==64:
            offset=p*P
        elif FIX==2:
            offset=p+(p>>7)*((P-1)*128)
        elif FIX==3:
            offset=(p//K)*(K*P)+(p&127)
        else:
            offset=(p//K)*(K*P)+p%K
        if FIX==1:
            # p is always a multiple of 64. So is every address increment
            # after decomposing p into the 128-wide panel and its half.
            offset=tl.multiple_of(offset,64)
        a=tl.dot(tl.load(x+p),tl.load(w+offset),a,out_dtype=tl.int32)
    sx=tl.load(S+token)
    sw=tl.load(U+1536*e+col)
    v=_bf(a.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
    gate,up=tl.split(tl.trans(tl.reshape(v,(M,2,128)),(0,2,1)))
    z=_bf(gate*up*_inv(gate,S,8),True)
    tl.store(Y+row[:,None]*768+(j*128+tl.arange(0,128))[None,:],z,r[:,None]<n)


@triton.jit
def _columns(X,W,S,U,O,Packet,Y,P:tl.constexpr,K:tl.constexpr,FIX:tl.constexpr=0):
    i=tl.program_id(0)
    t=tl.load(Packet+i//6)
    n=t>>23
    p=i%6
    if n>0:
        if n>64:
            _panel_dot(X,W,S,U,O,Y,t,p,128,P,K,FIX)
        elif n<=32:
            _panel_dot(X,W,S,U,O,Y,t,p,32,P,K,FIX)
        else:
            _panel_dot(X,W,S,U,O,Y,t,p,64,P,K,FIX)


LAYOUTS=dict(mirror=(16,64),one=(1,64),half=(128,64),full=(256,64),
             expert=(1536,64),row128=(1,128),full128=(256,128))


def run(d,packet,w,case,ptr,fix=0):
    y=d["x"].new_empty((65536,768),dtype=torch.bfloat16)
    h=_columns[(639*6,)](d["x"],w,d["xs"],d["ws"],d["order"],packet,y,
                      *LAYOUTS[case],fix,num_warps=8,num_stages=2,enable_fp_fusion=False)
    if ptr is not None: ptr["gate"]=h
    return y


def study(paths,r,args,load,oracle,check):
    views={}
    def prepare(path):
        views.clear()
        d=load(path)
        raw=gate_panel.original(d["w"],(16,64))
        for name,spec in LAYOUTS.items():
            torch.cuda.synchronize()
            start=time.perf_counter()
            w=views[name]=gate_panel.weight(raw,spec)
            torch.cuda.synchronize()
            r.setdefault("pack_s",{}).setdefault(name,[]).append(time.perf_counter()-start)
            assert torch.equal(gate_panel.original(w,spec),raw)
        assert torch.equal(views["mirror"],d["w"]) and torch.equal(views["one"],views["row128"])
        return d

    r.update(layouts=LAYOUTS,deployable=False,requirement="One weight allocation reused by both stages")
    calls={name:lambda d,meta,c,s,ptr,case=name:run(d,meta[2],views[case],case,ptr) for name in LAYOUTS}
    if args.alignment:
        for name in ("row128","full128"):
            for fix,kind in enumerate(("hint","add","mask"),1):
                calls[name+"_"+kind]=lambda d,m,c,s,ptr,n=name,k=fix:run(d,m[2],views[n],n,ptr,k)
    probes(paths,r,args,prepare,oracle,check,calls,True,"alignment" if args.alignment else "gpanel")
