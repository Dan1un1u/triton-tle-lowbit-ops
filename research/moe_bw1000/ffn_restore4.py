"""M112. Count and schedule scale loads independently of the K64 contraction.

M96 generates a distinct VM load and VM wait at each quarter's store.
Check if presenting a vector to the four stores at once avoids waits.
"""
import triton
import triton.language as tl
import torch
from ffn_halves import _stage_out
from ffn_quarter_dw import _multiply,run as control
from ffn_dw_live import pack_checked
from ffn_round import _bf
from ffn_shared_dw import LAYOUTS
from ffn_compare import probes


@triton.jit
def _consume(Y,A,S,W,R,c,valid,M:tl.constexpr,N:tl.constexpr):
    if N==64:
        out=_bf(A.to(tl.float32)*S[:,None]*W[None,:],True)
        tl.store(Y+R[:,None]*2048+c+tl.arange(0,N)[None,:],out,valid[:,None])
    else:
        a,b=tl.split(tl.trans(tl.reshape(A,(M,2,N//2)),(0,2,1)))
        w1,w2=tl.split(tl.trans(tl.reshape(W,(2,N//2)),(1,0)))
        _consume(Y,a,S,w1,R,c,valid,M,N//2)
        _consume(Y,b,S,w2,R,c+N//2,valid,M,N//2)


@triton.jit
def _split4(Y,A,S,w,R,c,valid,M:tl.constexpr):
    a,b=tl.split(tl.trans(tl.reshape(A,(M,2,128)),(0,2,1)))
    p,q=tl.split(tl.trans(tl.reshape(a,(M,2,64)),(0,2,1)))
    r,s=tl.split(tl.trans(tl.reshape(b,(M,2,64)),(0,2,1)))
    _consume(Y,p,S,w[0],R,c,valid,M,64)
    _consume(Y,q,S,w[1],R,c+64,valid,M,64)
    _consume(Y,r,S,w[2],R,c+128,valid,M,64)
    _consume(Y,s,S,w[3],R,c+192,valid,M,64)


@triton.jit
def _want(U,start):
    pos=U+start+tl.arange(0,64)
    return tl.load(pos),tl.load(pos+64),tl.load(pos+128),tl.load(pos+192)


@triton.jit
def _once(X,W,S,U,Y,t,j,P:tl.constexpr,M:tl.constexpr,MODE:tl.constexpr):
    c=j*256
    start=((t>>16)&127)*2048+c
    if MODE==3:
        v=tl.load(U+start+tl.arange(0,256))
    if MODE==4:
        w=_want(U,start)
    a,s,row,e,valid=_multiply(X,W,S,t,j,M,P,64)
    if MODE==0:
        _stage_out(Y,a,s,U+e*2048,row,c,valid,M,256,4)
    elif MODE==1 or MODE==3:
        if MODE==1:
            v=tl.load(U+start+tl.arange(0,256))
        _consume(Y,a,s,v,row,c,valid,M,256)
    elif MODE==2 or MODE==4:
        if MODE==2:
            w=_want(U,start)
        _split4(Y,a,s,w,row,c,valid,M)
    else:
        # Two at a time, so that the operand life is bounded.
        x,y=tl.split(tl.trans(tl.reshape(a,(M,2,128)),(0,2,1)))
        lo=tl.load(U+start+tl.arange(0,128))
        _consume(Y,x,s,lo,row,c,valid,M,128)
        hi=tl.load(U+start+128+tl.arange(0,128))
        _consume(Y,y,s,hi,row,c+128,valid,M,128)


@triton.jit
def _down_scale(X,W,S,U,T,Y,P:tl.constexpr,MODE:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(T+pid//8)
    if (t>>23)>64:
        _once(X,W,S,U,Y,t,pid%8,P,128,MODE)
    elif (t>>23)>32:
        _once(X,W,S,U,Y,t,pid%8,P,64,MODE)
    elif t>0:
        _once(X,W,S,U,Y,t,pid%8,P,32,MODE)


CASES={"inline":0,"joint":1,"slice4":2,"pre_joint":3,"pre_slice4":4,"half":5}


def run(c,w,s,u,packet,layout,mode,ptr=None):
    p,k=LAYOUTS[layout]
    assert k==64 and w._ffn_panel_mode==layout
    out=c.new_empty((65536,2048),dtype=torch.bfloat16)
    obj=_down_scale[(639*8,)](c,w,s,u,packet,out,p,mode,num_warps=8,num_stages=2,
                                sched_latency="mmac5-ds10",enable_fp_fusion=False)
    if ptr is not None: ptr["down"]=obj
    return out


def study(paths,r,args,load,oracle,check):
    packed=None
    layout=args.restore4
    def fetch(path):
        nonlocal packed
        d=load(path)
        packed=pack_checked(d["dw"],layout)
        return d
    changes={key:lambda d,meta,c,s,ptr,k=mode:run(c,packed,s,d["dws"],meta[2],layout,k,ptr)
             for key,mode in CASES.items()}
    changes["baseline_packed"]=lambda d,meta,c,s,ptr:control(c,packed,s,d["dws"],meta[2],layout,ptr)
    r.update(layout=layout,stage_modes=CASES)
    probes(paths,r,args,fetch,oracle,check,changes,False,"restore4")
