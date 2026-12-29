"""M74. Maintain prepacked p16n panels, trade fragment traffic for reuse."""
import torch
import triton
import triton.language as tl
from ffn_round import _inv,_bf


@triton.jit
def _close(A,S,U,Y,r,live,col,slot,sx,M:tl.constexpr,INV:tl.constexpr):
    ws=tl.load(U+col+tl.arange(0,256))
    a=_bf(A.to(tl.float32)*sx[:,None]*ws[None,:],True).to(tl.float32)
    g,u=tl.split(tl.trans(tl.reshape(a,(M,2,128)),(0,2,1)))
    out=_bf(g*u*_inv(g,S,INV),True)
    tl.store(Y+r[:,None]*768+slot+tl.arange(0,128)[None,:],out,live[:,None])


@triton.jit
def _more(X,W,S,U,O,Y,t,j,M:tl.constexpr,P:tl.constexpr,K:tl.constexpr,INV:tl.constexpr):
    origin=t&65535
    expert=(t>>16)&127
    i=tl.arange(0,M)
    live=i<(t>>23)
    row=origin+i
    src=tl.load(O+row,live,0).to(tl.int32)//8
    c=j*(256*P)+tl.arange(0,256*P)
    k=tl.arange(0,K)
    x=X+src[:,None]*2048+k[None,:]
    w=W+expert*1536*2048+((c//16)*32768+(c%16)*64)[None,:]+k[:,None]
    a=tl.zeros((M,256*P),tl.int32)
    for p in range(0,2048,64):
        a=tl.dot(tl.load(x+p),tl.load(w+p*16),a,out_dtype=tl.int32)
        if K==32:
            a=tl.dot(tl.load(x+p+32),tl.load(w+p*16+32),a,out_dtype=tl.int32)
    sx=tl.load(S+src)
    cc=expert*1536+j*256*P
    yy=j*128*P
    if P==1:
        _close(a,S,U,Y,row,live,cc,yy,sx,M,INV)
    else:
        a0,a1=tl.split(tl.trans(tl.reshape(a,(M,2,256)),(0,2,1)))
        _close(a0,S,U,Y,row,live,cc,yy,sx,M,INV)
        _close(a1,S,U,Y,row,live,cc+256,yy+128,sx,M,INV)


@triton.jit
def _repeat_x(X,W,S,U,O,Packet,Y,P:tl.constexpr,K:tl.constexpr,INV:tl.constexpr):
    tile=tl.program_id(0)//(6//P)
    col=tl.program_id(0)%(6//P)
    t=tl.load(Packet+tile)
    n=t>>23
    if n>64:
        _more(X,W,S,U,O,Y,t,col,128,P,K,INV)
    elif n>32:
        _more(X,W,S,U,O,Y,t,col,64,P,K,INV)
    elif n>0:
        _more(X,W,S,U,O,Y,t,col,32,P,K,INV)


CASES={
    "one":(1,64,8,8),
    "one_max":(1,64,8,9),
    "register":(1,64,4,8),
    "wide":(2,64,8,8),
    "wide32":(2,32,8,8),
    "wide16":(2,64,16,8),
}


def run(d,meta,key,h=None):
    p,k,w,inv=CASES[key]
    y=d["x"].new_empty((65536,768),dtype=torch.bfloat16)
    obj=_repeat_x[(639*(6//p),)](d["x"],d["w"],d["xs"],d["ws"],d["order"],meta[2],
                        y,p,k,inv,num_warps=w,num_stages=2,enable_fp_fusion=False)
    if h is not None: h["gate"]=obj
    return y


def study(*args):
    from ffn_compare import probes
    report=args[1]
    from ffn_recipe import validate_grid
    validate_grid("max26",report)
    validate_grid("tier61",report)
    choices={key:lambda d,m,c,s,h,name=key:run(d,m,name,h) for key in CASES}
    probes(*args,choices,True,"fragments")
