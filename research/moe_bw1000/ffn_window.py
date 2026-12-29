"""M111. CTA address locality at constant descriptor and row ordering.

Tile group sizes are chosen to span 1 to 3 bands of an in-flight CU
window. No change to the routing metadata or the mathematical inputs.
"""
import torch
import triton
import triton.language as tl

from ffn_compare import probes
from ffn_width import _body
from ffn_quarter_dw import _quarter,run as original
from ffn_dw_live import pack_checked
from ffn_shared_dw import LAYOUTS


@triton.jit
def _locate(pid,N:tl.constexpr,B:tl.constexpr,DIAGONAL:tl.constexpr):
    # Each complete B x N rectangle visits every segment exactly once.
    # The last rectangle has one masked row when B > 1.
    row=(pid//(B*N))*B+pid%B
    col=pid//B%N
    if DIAGONAL:
        if N==8:
            col=col^(row & 7)
        else:
            col=(col+(row & 3))%6
    return row,col


@triton.jit
def _window_down(X,W,S,U,T,Y,P:tl.constexpr,B:tl.constexpr,D:tl.constexpr):
    row,j=_locate(tl.program_id(0),8,B,D)
    t=tl.load(T+row,row<639,0)
    if (t>>23)>64:
        _quarter(X,W,S,U,Y,t,j,128,P,64)
    elif (t>>23)>32:
        _quarter(X,W,S,U,Y,t,j,64,P,64)
    elif t>0:
        _quarter(X,W,S,U,Y,t,j,32,P,64)


@triton.jit
def _window_gate(X,W,S,U,O,T,Y,B:tl.constexpr,D:tl.constexpr):
    row,j=_locate(tl.program_id(0),6,B,D)
    t=tl.load(T+row,row<639,0)
    if (t>>23)>64:
        _body(X,W,S,U,O,Y,t,j,True,128,256,64)
    elif (t>>23)>32:
        _body(X,W,S,U,O,Y,t,j,True,64,256,64)
    elif t>0:
        _body(X,W,S,U,O,Y,t,j,True,32,256,64)


CASES={"direct":(1,False),"diagonal":(1,True),"band4":(4,False),
       "band16":(16,False),"band32":(32,False),"band16_diag":(16,True)}


def call(batch,meta,c,s,ptr,packed,layout,gate,key):
    b,diag=CASES[key]
    n=640
    if gate:
        y=batch["x"].new_empty((65536,768),dtype=torch.bfloat16)
        h=_window_gate[(n*6,)](batch["x"],batch["w"],batch["xs"],batch["ws"],
                        batch["order"],meta[2],y,b,diag,
                        num_warps=8,num_stages=2,enable_fp_fusion=False)
    else:
        p,k=LAYOUTS[layout]
        assert packed._ffn_panel_mode==layout and k==64
        y=c.new_empty((65536,2048),dtype=torch.bfloat16)
        h=_window_down[(n*8,)](c,packed,s,batch["dws"],meta[2],y,p,b,diag,
                        num_warps=8,num_stages=2,enable_fp_fusion=False,sched_latency="mmac5-ds10")
    if ptr is not None: ptr["gate" if gate else "down"]=h
    return y


def study(paths,r,args,load,oracle,check):
    packed=None
    layout=args.window
    gate=layout==0
    def fetch(path):
        nonlocal packed
        d=load(path)
        if not gate: packed=pack_checked(d["dw"],layout)
        return d
    changes={key:lambda d,meta,c,s,ptr,k=key:call(d,meta,c,s,ptr,packed,layout,gate,k) for key in CASES}
    if not gate:
        changes["baseline_packed"]=lambda d,meta,c,s,ptr:original(c,packed,s,d["dws"],meta[2],layout,ptr)
    r.update(window=layout,permutation=CASES)
    probes(paths,r,args,fetch,oracle,check,changes,gate,"window")
