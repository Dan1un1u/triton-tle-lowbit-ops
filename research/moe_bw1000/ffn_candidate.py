"""Experimental, opt-in Prefill branches. All scales and both BF16 roundings retained."""
import torch
import triton
import triton.language as tl

from qwen3_int8.int8_gemm import _scaled_gemm_tile
import ffn_ops as ops


@triton.jit
def _down_strip(X,W,XS,WS,Ends,TileEnds,Owner,Y,N:tl.constexpr):
    # Slice offset is carried by the base addresses of W and WS. Keep
    # the physical 2048 x 768 expert pitch and the S296 K loop exactly.
    pid=tl.program_id(0)
    tile=pid//(N//128)
    col=pid%(N//128)
    e=tl.load(Owner+tile)
    if e<128:
        start=tl.load(Ends+e-1,e>0,0)
        stop=tl.load(Ends+e)
        first=tl.load(TileEnds+e-1,e>0,0)
        pid2=(tile-first)*(N//128)+col
        _scaled_gemm_tile(X+start*768,W+e*(2048*768),XS+start,WS+e*2048,
                          Y+start*N,pid2,stop-start,N,768,768,1,768,1,N,1,128,128,128)


@triton.jit
def _mix_strip(Y,Weights,Inv,Z,Factor:tl.constexpr,N:tl.constexpr):
    pid=tl.program_id(0)
    token=pid//(N//256)
    col=(pid%(N//256))*256+tl.arange(0,256)
    r=token*8+tl.arange(0,8)
    idx=tl.load(Inv+r)
    v=tl.load(Y+idx[:,None]*N+col[None,:]).to(tl.float32)
    p=tl.load(Weights+r).to(tl.float32)
    z=tl.sum(v*p[:,None],axis=0)
    tl.store(Z+token*2048+col,z*Factor)


STRIPS={"strip2048":2048,"strip1024":1024,"strip512":512,"strip256":256}


def strips(d,c,s,inv,n,store=None):
    """A single scratch strip circulates. Copy for all-intermediate checks only."""
    meta=ops.maps(d["counts"])
    buf=torch.empty((65536,n),device=c.device,dtype=torch.bfloat16)
    z=torch.empty((8192,2048),device=c.device,dtype=torch.bfloat16)
    ws=d["dws"].view(128,2048)
    evidence=[]
    for lo in range(0,2048,n):
        k=_down_strip[(ops.TILES*(n//128),)](c,d["dw"][:,lo:lo+n],s,ws[:,lo:lo+n],*meta,buf,n,
                                           num_warps=8,num_stages=2,enable_fp_fusion=False)
        q=_mix_strip[(8192*(n//256),)](buf,d["weights"],inv,z[:,lo:lo+n],d["factor"],n,
                                       num_warps=1,num_stages=1,enable_fp_fusion=False)
        if store is not None:
            assert store.setdefault("down",k) is k and store.setdefault("mix",q) is q
            evidence.append(buf.clone())
    return torch.cat(evidence,dim=1) if evidence else buf,z


def forward(d,arm,store=None):
    inv=ops.invert(d["order"])
    h=ops.gate(d,ops.maps(d["counts"]),store)
    c,s=ops.encode(h,store)
    if arm in STRIPS:
        y,z=strips(d,c,s,inv,STRIPS[arm],store)
        return c,s,y,z
    raise ValueError(arm)
