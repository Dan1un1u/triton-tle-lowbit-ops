"""M143. Separate FP16 APIs with the mathematical schedule used inside MoE.

The actual MoE does not spill a Gate/Up pair. A standalone Gate must do so
and a standalone Down must scatter the results into the original route order.
Keep that work inside both timers, even when it changes the best schedule.
"""
import torch
import triton
import triton.language as tl
from ffn_quarter_dw import _multiply
from ffn_scaled import _restore
from ffn_recipe import PITCH


@triton.jit
def _emit(Result,A,S,U,target,j,valid,M:tl.constexpr,N:tl.constexpr,G:tl.constexpr,
          START:tl.constexpr,FMA:tl.constexpr):
    if N==64:
        if G:
            off=target*1536+j*128+(START%128)+(START//128)*768
        else:
            off=target*2048+j*256+START
        out=_restore(A,S,U,M,N,FMA)
        tl.store(Result+off[:,None]+tl.arange(0,64)[None,:],out,valid[:,None])
    else:
        a,b=tl.split(tl.trans(tl.reshape(A,(M,2,N//2)),(0,2,1)))
        x,y=tl.split(tl.trans(tl.reshape(U,(2,N//2)),(1,0)))
        _emit(Result,a,S,x,target,j,valid,M,N//2,G,START,FMA)
        _emit(Result,b,S,y,target,j,valid,M,N//2,G,START+N//2,FMA)


@triton.jit
def _physical(X,W,S,U,O,Y,t,j,M:tl.constexpr,G:tl.constexpr,H:tl.constexpr,FMA:tl.constexpr):
    if G:
        row=(t&65535)+tl.arange(0,M)
        valid=tl.arange(0,M)<(t>>23)
        e=(t>>16)&127
        target=tl.load(O+row,valid,0).to(tl.int32)
        ix=target//8
        col=j*256+tl.arange(0,256)
        k=tl.arange(0,64)
        x=X+ix[:,None]*H+k[None,:]
        w=W+e*1536*2048+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
        a=tl.zeros((M,256),tl.int32)
        for p in range(0,2048,64):
            a=tl.dot(tl.load(x+p),tl.load(w+p*16),a,out_dtype=tl.int32)
        s=tl.load(S+ix)
        sw=tl.load(U+e*1536+col)
    else:
        a,s,row,e,valid=_multiply(X,W,S,t,j,M,16,64)
        target=tl.load(O+row,valid,0).to(tl.int32)
        sw=tl.load(U+e*2048+j*256+tl.arange(0,256))
    _emit(Y,a,s,sw,target,j,valid,M,256,G,0,FMA)


@triton.jit
def _separate(X,W,S,U,O,Y,Task,G:tl.constexpr,H:tl.constexpr,FMA:tl.constexpr):
    pid=tl.program_id(0)
    parts:tl.constexpr=6 if G else 8
    t=tl.load(Task+pid//parts)
    j=pid%parts
    if (t>>23)>64:
        _physical(X,W,S,U,O,Y,t,j,128,G,H,FMA)
    elif (t>>23)>32:
        _physical(X,W,S,U,O,Y,t,j,64,G,H,FMA)
    elif t>0:
        _physical(X,W,S,U,O,Y,t,j,32,G,H,FMA)


def register(models,d,batch,x,h,pkt,save,encode,encode3,tiles):
    assert PITCH["p_u1"]==2112
    def gate(key,padded,z):
        def run():
            a,s=encode(x,"p_u1" if padded else None)
            out=x.new_empty((65536,1536))
            save(key,_separate[(tiles*6,)](a,d["w"],s,d["ws"],d["order"],out,pkt,True,
                    a.stride(0),z,num_warps=8,num_stages=2,enable_fp_fusion=False))
            return out
        models["gate"][key]=run
    def down(key,z):
        def run():
            a,s=encode3(h,torch.empty_like(h,dtype=torch.int8),16,False,False,False)
            out=h.new_empty((65536,2048))
            save(key,_separate[(tiles*8,)](a,batch["dw"],s,d["dws"],d["order"],out,pkt,False,768,z,
                    num_warps=8,num_stages=2,sched_latency="mmac5-ds10",enable_fp_fusion=False))
            return out
        models["down"][key]=run
    gate("wide",False,0)
    gate("wide_padded",True,0)
    gate("wide_padded_fma",True,1)
    down("panel16_group",0)
    down("panel16_fma",1)


def diagnose(d,x,h,bucket,control,candidate,encode,encode3):
    """Recreate every FP16 discrepancy, keeping the initial FP32 product.

    Test last multiply -> half directly vs multiply -> float -> half.
    A product of two FP32 values is exact in NumPy float64 here. Use CPU
    conversion to avoid unconsciously lowering the oracle the same way.
    """
    import numpy as np
    from ffn_vendor import gate_panel,gate_weight_column_order
    rows,col=(control.view(torch.int16)!=candidate.view(torch.int16)).nonzero(as_tuple=True)
    n=len(rows)
    assert n<=250000
    report=dict(differences=n,total=control.numel())
    if not n: return report
    order=d["order"].long()
    inv=torch.empty_like(order)
    inv[order]=torch.arange(len(order),device=order.device)
    pos=inv[rows]
    lab=torch.arange(128,device=order.device).repeat_interleave(d["counts"].long())
    e=lab[pos]
    if bucket=="gate":
        ix=rows//8
        c,s=encode(x,"p_u1")
        weight=gate_weight_column_order(gate_panel.original(d["w"],(16,64)),packed=False)
        scale=gate_weight_column_order(d["ws"],packed=False).reshape(128,1536)
    else:
        assert bucket=="down"
        ix=pos
        c,s=encode3(h,torch.empty_like(h,dtype=torch.int8),16,False,False,False)
        weight=d["dw"]
        scale=d["dws"].reshape(128,2048)
    lhs=c[ix].cpu().numpy().astype(np.int32)
    rhs=weight[e,col].cpu().numpy().astype(np.int32)
    inner=(lhs*rhs).sum(axis=1,dtype=np.int32)
    mid=inner.astype(np.float32)*s.flatten()[ix].float().cpu().numpy()
    full=mid.astype(np.float64)*scale[e,col].float().cpu().numpy()
    direct=full.astype(np.float16).view(np.uint16)
    staged=full.astype(np.float32).astype(np.float16).view(np.uint16)
    for key,tensor in (("packet",control),("paired_fma",candidate)):
        got=tensor[rows,col].contiguous().cpu().numpy().view(np.uint16)
        report[key]=dict(direct=int((got==direct).sum()),staged=int((got==staged).sum()),
                         neither=int(((got!=direct)&(got!=staged)).sum()))
    return report
