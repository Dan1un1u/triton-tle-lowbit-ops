"""M101. Same Gate/Up panels. Change MMAC ownership or starting panel, one at a time."""
import torch
import triton
import triton.language as tl
from ffn_round import _bf,_inv
from ffn_compare import probes
from ffn_pitch_live import prepare


@triton.jit
def _inner(X,W,S,U,O,Y,t,j,M:tl.constexpr,DIR:tl.constexpr,STRIDE:tl.constexpr):
    r=tl.arange(0,M)
    row=(t&65535)+r
    count=t>>23
    e=(t>>16)&127
    col=j*256+tl.arange(0,256)
    k=tl.arange(0,64)
    ix=tl.load(O+row,r<count,0).to(tl.int32)//8
    x=X+ix[:,None]*STRIDE+k[None,:]
    w=W+e*1536*2048+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
    if DIR==1 or DIR==2:
        a=tl.zeros((256,M),tl.int32)
        for p in range(0,2048,64):
            a=tl.dot(tl.trans(tl.load(w+p*16)),tl.trans(tl.load(x+p)),a,out_dtype=tl.int32)
    else:
        a=tl.zeros((M,256),tl.int32)
        for p in range(0,2048,64):
            if DIR==3:
                # Different K phases for six CTAs reading the same activation.
                off=(p+j*320)&2047
            elif DIR==4:
                # Keep activation sharing, put successive row tiles at
                # different positions in the weight panel.
                off=(p+((t>>7)&31)*320)&2047
            elif DIR==5:
                off=tl.multiple_of((p+j*320)&2047,64)
            elif DIR==6:
                off=tl.multiple_of((p+((t>>7)&31)*320)&2047,64)
            elif DIR==7:
                off=((p//64+j*5)&31)*64
            elif DIR==8:
                off=((p//64+((t>>7)&31)*5)&31)*64
            elif DIR==9:
                off=tl.multiple_of(p^(j*320),64)
            elif DIR==10:
                off=tl.multiple_of(p^(((t>>7)&31)*64),64)
            else:
                off=p
            a=tl.dot(tl.load(x+off),tl.load(w+off*16),a,out_dtype=tl.int32)
    sx=tl.load(S+ix)
    sw=tl.load(U+e*1536+col)
    if DIR==2:
        v=_bf(a.to(tl.float32)*sx[None,:]*sw[:,None],True).to(tl.float32)
        gate,up=tl.split(tl.trans(tl.reshape(v,(2,128,M)),(1,2,0)))
        z=tl.trans(_bf(gate*up*_inv(gate,S,8),True))
    else:
        if DIR==1:
            b=tl.trans(a)
        else:
            b=a
        v=_bf(b.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
        gate,up=tl.split(tl.trans(tl.reshape(v,(M,2,128)),(0,2,1)))
        z=_bf(gate*up*_inv(gate,S,8),True)
    tl.store(Y+row[:,None]*768+j*128+tl.arange(0,128)[None,:],z,r[:,None]<count)


@triton.jit
def _rotate(X,W,S,U,O,T,Y,DIR:tl.constexpr,STRIDE:tl.constexpr):
    i=tl.program_id(0)
    t=tl.load(T+i//6)
    n=t>>23
    if n>0:
        if n>64:
            _inner(X,W,S,U,O,Y,t,i%6,128,DIR,STRIDE)
        elif n<=32:
            _inner(X,W,S,U,O,Y,t,i%6,32,DIR,STRIDE)
        else:
            _inner(X,W,S,U,O,Y,t,i%6,64,DIR,STRIDE)


def run(d,packet,mode,x,ptr):
    y=x.new_empty((65536,768),dtype=torch.bfloat16)
    k=_rotate[(639*6,)](x,d["w"],d["xs"],d["ws"],d["order"],packet,y,
                         mode,x.stride(0),num_warps=8,num_stages=2,enable_fp_fusion=False)
    if ptr is not None: ptr["gate"]=k
    return y


def study(paths,r,args,load,oracle,check):
    def fetch(path):
        d=load(path)
        d["alternate"]=prepare(d,"pitch99",{})["x"]
        return d
    names=("base","swap_acc","swap_tail","phase_col","phase_row",
           "align_col","align_row","index_col","index_row","xor_col","xor_row")
    active=(0,3,4,5,6,7,8,9,10) if args.phase else range(5)
    # Both sources contain the same codes. Producer time is excluded from
    # all arms in this Ready/TopK benchmark, including the pitched control.
    calls={f"{pitch}_{n}":lambda d,m,c,s,ptr,i=i,key=key:run(d,m[2],i,d[key],ptr)
           for key,pitch in (("x",2048),("alternate",2112)) for i in active for n in (names[i],)}
    r.update(orientation=[names[i] for i in active],base_pitch=[2048,2112])
    probes(paths,r,args,fetch,oracle,check,calls,True,"phase" if args.phase else "orientation")
