"""M54. Materialized FP16 operator boundaries, independent of the model fast path.
Use the 16x64 resident Gate panel, adaptive row counts and S296 Down stride.
"""
import torch
import triton
import triton.language as tl
from ffn_round import _inv
from portable.swiglu import _swiglu_round_codes
from moe_next import binary_id
from moe_replay import l2
import ffn_ops as ops
from ffn_quarter_dw import _multiply


@triton.jit
def _piece(X,W,SX,SW,Order,Z,t,j,G:tl.constexpr,M:tl.constexpr,INDEXED:tl.constexpr):
    n=t>>23
    e=(t>>16)&127
    start=t&65535
    i=tl.arange(0,M)
    target=tl.load(Order+start+i,i<n,0).to(tl.int32)
    b=tl.arange(0,128)
    col=j*128+b
    if G:
        ix=target//8
        original=(j%6)*256+(j//6)*128+b
        u=tl.arange(0,64)
        x=X+ix[:,None]*2048+u[None,:]
        w=W+e*1536*2048+((original//16)*32768+(original%16)*64)[None,:]+u[:,None]
        a=tl.zeros((M,128),tl.int32)
        for k in range(0,2048,64):
            a=tl.dot(tl.load(x+k),tl.load(w+k*16),a,out_dtype=tl.int32)
        sw=tl.load(SW+e*1536+original)
        width:tl.constexpr=1536
    else:
        if INDEXED:
            ix=target
        else:
            ix=start+tl.where(i<n,i,0)
        x=X+ix[:,None]*768+b[None,:]
        w=W+e*2048*768+col[None,:]*768+b[:,None]
        a=tl.zeros((M,128),tl.int32)
        for k in range(0,768,128):
            a=tl.dot(tl.load(x+k),tl.load(w+k),a,out_dtype=tl.int32)
        sw=tl.load(SW+e*2048+col)
        width:tl.constexpr=2048
    sx=tl.load(SX+ix)
    value=a.to(tl.float32)*sx[:,None]*sw[None,:]
    tl.store(Z+target[:,None]*width+col[None,:],value,i[:,None]<n)


@triton.jit
def _unpacked(X,W,SX,SW,Task,Order,Z,G:tl.constexpr,INDEXED:tl.constexpr):
    block=tl.program_id(0)
    parts:tl.constexpr=12 if G else 16
    t=tl.load(Task+block//parts)
    j=block%parts
    n=t>>23
    if n>0:
        if n>64:
            _piece(X,W,SX,SW,Order,Z,t,j,G,128,INDEXED)
        elif (not G) and n<=32:
            _piece(X,W,SX,SW,Order,Z,t,j,G,32,INDEXED)
        else:
            _piece(X,W,SX,SW,Order,Z,t,j,G,64,INDEXED)


@triton.jit
def _slice(GU,row,c):
    idx=row[:,None]*1536+c[None,:]
    g=tl.load(GU+idx).to(tl.float32)
    u=tl.load(GU+idx+768).to(tl.float32)
    return (g*_inv(g,GU,8)*u).to(tl.float16).to(tl.float32)


@triton.jit
def _part(y,s,r):
    first=y*r[:,None]
    z=tl.fma(tl.fma(-first,s[:,None],y),r[:,None],first)
    return _swiglu_round_codes(z)


@triton.jit
def _triple(GU,Order,Y,S,R:tl.constexpr,GATE:tl.constexpr,RESTORE:tl.constexpr,
            INDEXED:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    j=tl.arange(0,256)
    pos=row[:,None]*768+j[None,:]
    if GATE:
        a=_slice(GU,row,j)
        b=_slice(GU,row,j+256)
        c=_slice(GU,row,j+512)
    else:
        if INDEXED:
            idx=pos
        else:
            idx=tl.load(Order+row).to(tl.int32)[:,None]*768+j[None,:]
        a=tl.load(GU+idx).to(tl.float32)
        b=tl.load(GU+idx+256).to(tl.float32)
        c=tl.load(GU+idx+512).to(tl.float32)
    peak=tl.max(tl.maximum(tl.maximum(tl.abs(a),tl.abs(b)),tl.abs(c)),1)
    step=peak*(1./127.)
    safe=tl.where(step>0.,step,1.)
    inv=1./safe
    qa=_part(a,safe,inv)
    qb=_part(b,safe,inv)
    qc=_part(c,safe,inv)
    if RESTORE:
        tl.store(Y+pos,qa.to(tl.float32)*step[:,None])
        tl.store(Y+pos+256,qb.to(tl.float32)*step[:,None])
        tl.store(Y+pos+512,qc.to(tl.float32)*step[:,None])
    else:
        tl.store(Y+pos,qa)
        tl.store(Y+pos+256,qb)
        tl.store(Y+pos+512,qc)
        tl.store(S+row,step)


@triton.jit
def _public_out(Y,Acc,CS,WS,r,c,valid,M:tl.constexpr,N:tl.constexpr):
    # Only the public FP16 endpoint. Preserve unquantized projection
    # output order for a standalone comparison with the FP16 API.
    if N==64:
        v=tl.arange(0,N)
        scale=tl.load(WS+c+v)
        out=Acc.to(tl.float32)*CS[:,None]*scale[None,:]
        tl.store(Y+r[:,None]*2048+c+v[None,:],out,valid[:,None])
    else:
        a,b=tl.split(tl.trans(tl.reshape(Acc,(M,2,N//2)),(0,2,1)))
        _public_out(Y,a,CS,WS,r,c,valid,M,N//2)
        _public_out(Y,b,CS,WS,r,c+N//2,valid,M,N//2)


@triton.jit
def _scatter4(X,W,S,U,Order,Y,t,j,M:tl.constexpr,P:tl.constexpr):
    a,s,row,e,valid=_multiply(X,W,S,t,j,M,P,64)
    dest=tl.load(Order+row,valid,0).to(tl.int32)
    _public_out(Y,a,s,U+2048*e,dest,256*j,valid,M,256)


@triton.jit
def _ordered4(X,W,S,U,Task,Order,Y,P:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Task+pid//8)
    if (t>>23)>64:
        _scatter4(X,W,S,U,Order,Y,t,pid%8,128,P)
    elif (t>>23)>32:
        _scatter4(X,W,S,U,Order,Y,t,pid%8,64,P)
    elif t>0:
        _scatter4(X,W,S,U,Order,Y,t,pid%8,32,P)


def cases(d,x,g,h,pkt,base_gate,base_down,restored,val,batches=None,narrowing=None):
    from ffn_vendor import encode
    handles={}
    def save(key,trigger):
        assert handles.setdefault(key,trigger) is trigger
    def gate():
        c,s=encode(x)
        z=torch.empty_like(g)
        save("gate",_unpacked[(ops.TILES*12,)](c,d["w"],s,d["ws"],pkt,d["order"],z,True,False,
                 num_warps=4,num_stages=2,kpack=2,enable_fp_fusion=False))
        return z
    def encode3(mat,out,n,gu,restore,index):
        step=torch.empty(65536,device=mat.device,dtype=torch.float32)
        k=_triple[(65536//n,)](mat,d["order"],out,step,n,gu,restore,index,
                      num_warps=4,num_stages=1,enable_fp_fusion=False)
        save(f"encode{n}_{gu}_{restore}_{index}",k)
        return out,step
    def down(index):
        q,s=encode3(h,torch.empty_like(h,dtype=torch.int8),16,False,False,index)
        z=torch.empty((65536,2048),device=h.device,dtype=h.dtype)
        save("down"+str(index),_unpacked[(ops.TILES*16,)](q,d["dw"],s,d["dws"],pkt,d["order"],z,False,index,
                     num_warps=8,num_stages=2,sched_latency="mmac5-ds10",enable_fp_fusion=False))
        return z
    def sw(n,to_fp16):
        dst=torch.empty_like(h,dtype=h.dtype if to_fp16 else torch.int8)
        code=encode3(g,dst,n,True,to_fp16,False)
        return code[0] if to_fp16 else code
    models={"gate":{"adaptive":gate},"down":{"adaptive":lambda:down(False),"gather_in_dot":lambda:down(True)},
            "swiglu":{"restore8":lambda:sw(8,True),"restore16":lambda:sw(16,True),
                      "codes8":lambda:sw(8,False),"codes16":lambda:sw(16,False)}}
    from ffn_recipe import DW
    from ffn_shared_dw import LAYOUTS
    def panel_down(w,p):
        q,s=encode3(h,torch.empty_like(h,dtype=torch.int8),16,False,False,False)
        z=torch.empty((65536,2048),device=h.device,dtype=h.dtype)
        save("public"+str(p),_ordered4[(ops.TILES*8,)](q,w,s,d["dws"],pkt,d["order"],z,p,
                 num_warps=8,num_stages=2,sched_latency="mmac5-ds10",enable_fp_fusion=False))
        return z
    for arm,batch in (batches or {}).items():
        if arm in DW:
            p,k=LAYOUTS[DW[arm]]
            assert k==64 and batch["dw"]._ffn_panel_mode==DW[arm]
            models["down"]["panel"+str(p)]=lambda w=batch["dw"],p=p:panel_down(w,p)
    if "p_u1" in (batches or {}):
        from ffn_external import register
        register(models,d,batches["p_u1"],x,h,pkt,save,encode,encode3,ops.TILES)
    for bucket,reference in (("gate",base_gate),("down",base_down),("swiglu",restored)):
        target=reference()
        for key,fn in list(models[bucket].items()):
            got=fn()
            if key.startswith("codes"):
                c,s=got
                assert c.dtype==torch.int8 and s.dtype==torch.float32
                got=(c.float()*s[:,None]).half()
            assert got.dtype==target.dtype and got.shape==target.shape
            val[bucket+"_"+key+"_l2_to_verified"]=l2(got,target)
            diff=int((got.view(torch.int16)!=target.view(torch.int16)).sum())
            print("M54",bucket,key,diff,flush=True)
            if key in ("wide_padded_fma","panel16_fma"):
                # M143b. The public boundary is FP16. Never include an
                # alternate narrowing sequence in the eligible results.
                from ffn_external import diagnose
                report=diagnose(d,x,h,bucket,target,got,encode,encode3)
                print("M143b",bucket,report,flush=True)
                narrowing[bucket]=report
                del models[bucket][key],got
                continue
            assert diff==0,(bucket,key,diff)
            del got
        del target
    return models,{k:binary_id(h) for k,h in handles.items()}
