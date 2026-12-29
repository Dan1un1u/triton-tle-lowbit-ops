"""M82. Let each expert CTA write the downstream layout once. Include
both the final-layer direct merge and the 47/48 cases with the next RMSNorm."""
import json
from pathlib import Path
import triton
import triton.language as tl
import torch
from mix_norm import _parity_sum, _merged_norm
from ffn_round import _bf
from ffn_candidate import mapped,restore
import ffn_ops as ops


@triton.jit
def _address(rows,cols,BAND:tl.constexpr,PITCH:tl.constexpr):
    if BAND<0:
        # M126 changes only the positions of a 256-BF16 column panel.
        if BAND==-5:
            return (rows[:,None]*2048+cols[None,:])^((rows[:,None]&7)*256)
        elif BAND==-6:
            # XOR changes bits 8..10 only. Each 256-element aligned group
            # within a row stays contiguous, including the last group.
            idx=(rows[:,None]*2048+cols[None,:])^((rows[:,None]&7)*256)
            return tl.max_contiguous(tl.multiple_of(idx,(1,256)),(1,256))
        elif BAND==-1:
            return rows[:,None]*2048+((cols[None,:]//256)^(rows[:,None]&7))*256+cols[None,:]%256
        elif BAND==-2:
            return (rows[:,None]*2048+((cols[None,:]//256)^((rows[:,None]>>3)&7))*256
                    +cols[None,:]%256)
        elif BAND==-3:
            return (rows[:,None]^(cols[None,:]//256))*2048+cols[None,:]
        else:
            tl.static_assert(BAND==-4)
            return (rows[:,None]//8*16384+(cols[None,:]//256)*2048+
                    (rows[:,None]%8)*256+cols[None,:]%256)
    elif BAND==2048:
        return rows[:,None]*PITCH+cols[None,:]
    else:
        return (cols[None,:]//BAND*65536+rows[:,None])*BAND+cols[None,:]%BAND


@triton.jit
def _placed(X,W,S,U,Perm,Y,t,j,M:tl.constexpr,BAND:tl.constexpr,PITCH:tl.constexpr,
            ORDER:tl.constexpr):
    off=t&65535
    e=(t>>16)&127
    i=tl.arange(0,M)
    r=off+i
    valid=i<(t>>23)
    row=tl.where(valid,r,off)
    b=tl.arange(0,128)
    col=j*128+b
    ax=X+row[:,None]*768+b[None,:]
    bw=W+e*2048*768+col[None,:]*768+b[:,None]
    z=tl.zeros((M,128),tl.int32)
    for u in range(0,768,128):
        z=tl.dot(tl.load(ax+u),tl.load(bw+u),z,out_dtype=tl.int32)
    sx=tl.load(S+row)
    sw=tl.load(U+2048*e+col)
    v=_bf(z.to(tl.float32)*sx[:,None]*sw[None,:],True)
    if ORDER==0:
        dst=r
    else:
        pos=tl.load(Perm+row).to(tl.int32)
        if ORDER==1:
            dst=pos
        else:
            dst=pos%8*8192+pos//8
    tl.store(Y+_address(dst,col,BAND,PITCH),v,valid[:,None])


@triton.jit
def _order_down(X,W,S,U,Perm,Packet,Y,BAND:tl.constexpr,PITCH:tl.constexpr,ORDER:tl.constexpr):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//16)
    n=t>>23
    j=pid%16
    if n>64:
        _placed(X,W,S,U,Perm,Y,t,j,128,BAND,PITCH,ORDER)
    elif n>32:
        _placed(X,W,S,U,Perm,Y,t,j,64,BAND,PITCH,ORDER)
    elif n>0:
        _placed(X,W,S,U,Perm,Y,t,j,32,BAND,PITCH,ORDER)


@triton.jit
def _order_read(A,Prob,Inv,Residual,Gamma,Skip,Codes,Scales,Factor:tl.constexpr,
                BAND:tl.constexpr,PITCH:tl.constexpr,ORDER:tl.constexpr,NORM:tl.constexpr):
    pid=tl.program_id(0)
    if NORM:
        token=pid
        col=tl.arange(0,2048)
    else:
        token=pid//8
        col=pid%8*256+tl.arange(0,256)
    route=token*8+tl.arange(0,8)
    if ORDER==0:
        row=tl.load(Inv+route)
    elif ORDER==1:
        row=route
    else:
        row=tl.arange(0,8)*8192+token
    prob=tl.load(Prob+route).to(tl.float32)
    v=tl.load(A+_address(row,col,BAND,PITCH)).to(tl.float32)
    off=token*2048+col
    if NORM:
        mix=_parity_sum(v*prob[:,None],2048)
        y=(mix*Factor).to(tl.bfloat16).to(tl.float32)
        total=y+tl.load(Residual+off).to(tl.float32)
        tl.store(Skip+off,total.to(tl.bfloat16))
        inv=tl.rsqrt(tl.sum(total*total,axis=0)*(1./2048.)+1.e-6)
        unit=(total*inv).to(tl.bfloat16).to(tl.float32)
        value=(unit*tl.load(Gamma+col).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        peak=tl.max(tl.abs(value),axis=0)
        ratio=value*(127./tl.where(peak>0.,peak,1.))
        q=tl.maximum(-127.,tl.minimum(127.,ratio))
        code=((q+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
        lo,hi=tl.split(tl.reshape(code.to(tl.uint8,bitcast=True),(1024,2)))
        packed=lo.to(tl.uint16)|(hi.to(tl.uint16)<<8)
        word=tl.arange(0,1024)
        plane=(token//256)*32+word//32
        dst=(plane*256+token%256)*32+word%32
        tl.store(Codes.to(tl.pointer_type(tl.uint16))+dst,packed,cache_modifier=".cs")
        tl.store(Scales+token,peak*(1./127.))
    else:
        mix=tl.sum(v*prob[:,None],axis=0)
        tl.store(Skip+off,mix*Factor)


CASES={
    "tier61":(2048,2048,0),
    "normal":(2048,2048,0),
    "pad64":(2048,2080,0),
    "pad128":(2048,2112,0),
    "panel128":(128,2048,0),
    "panel256":(256,2048,0),
    "token":(2048,2048,1),
    "rank":(2048,2048,2),
    "tok256":(256,2048,1),
}


def store(d,meta,name,ptr=None,poison=False):
    if name=="tier61":
        return restore(d["mid"],d["scale"],d["dw"],d["dws"],meta,name,ptr)
    band,pitch,order=CASES[name]
    out=d["down"].new_empty((65536,pitch))
    if poison: out.fill_(float("nan"))
    obj=_order_down[(639*16,)](d["mid"],d["dw"],d["scale"],d["dws"],d["order"],meta[2],out,
                   band,pitch,order,num_warps=8,num_stages=2,enable_fp_fusion=False,sched_latency="mmac5-ds10")
    if ptr is not None: ptr["down"]=obj
    return out


def restore_view(a,name,d):
    band,pitch,order=CASES[name]
    if band!=2048:
        a=a.view(2048//band,65536,band).transpose(0,1).reshape(65536,2048)
    if order==2: a=a.view(8,8192,2048).transpose(0,1).reshape(65536,2048)
    if order!=0: a=a[d["order"]]
    return a[:,:2048]


def finish(a,name,d,norm,ptr=None):
    if not norm and name=="tier61":
        return (ops.merge(a,d["weights"],d["inverse"],d["factor"],ptr),)
    y=torch.empty_like(d["out"])
    codes=torch.empty_like(y,dtype=torch.int8) if norm else None
    s=y.new_empty((8192,),dtype=torch.float32) if norm else None
    args=(a,d["weights"],d["inverse"],d["skip"] if norm else None,
          d["next_gamma"] if norm else None,y,codes,s,d["factor"])
    if name=="tier61":
        obj=_merged_norm[(8192,)](*args,6,True,num_warps=4,num_stages=1,enable_fp_fusion=False)
    else:
        obj=_order_read[(8192 if norm else 65536,)](*args,*CASES[name],norm,
                               num_warps=4 if norm else 1,num_stages=1,enable_fp_fusion=False)
    if ptr is not None: ptr["next" if norm else "mix"]=obj
    return (y,codes,s) if norm else (y,)


def study(paths,r,args,load,oracle,check):
    from bench_five import paired
    from ffn_prefill_router import mismatch
    from moe_next import binary_id
    from ffn_isa import inspect
    r.update(control="tier61",diagnostic=True,layouts=CASES)
    def save(): Path("ffn-place.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for f in paths:
        d=load(f)
        norm="next_gamma" in d
        assert norm==(d["call"]%48!=47)
        meta=mapped(ops.maps(d["counts"]),"tier61")
        truth=oracle(d)
        ref=finish(d["down"],"tier61",d,norm)
        row=dict(site=d["call"],checks={},alloc_bytes={})
        allowed=[]
        buf={}
        for name in CASES:
            st={}
            z=store(d,meta,name,st,True)
            view=restore_view(z,name,d)
            out=finish(z,name,d,False,st)[0]
            got=finish(z,name,d,norm,st)
            test=check(d,truth,(d["mid"],d["scale"],view,out))
            mismatch_next=[mismatch(a,b) for a,b in zip(got,ref,strict=True)]
            assert not mismatch(view,d["down"]),("incomplete write",name)
            row["checks"][name]=dict(**test,next_diff=mismatch_next)
            row["alloc_bytes"][name]=z.untyped_storage().nbytes()
            for k,obj in st.items():
                artifact=binary_id(obj)
                # Last layer uses the regular 8-way reduction instead of the panel.
                tag=name+"_"+k
                assert r["binaries"].setdefault(tag,artifact)==artifact
                if artifact["sha256"] not in r["isa"]:
                    r["isa"][artifact["sha256"]]=inspect(obj)
            if not any(mismatch_next) and test["ok"] and test["exact"]:
                allowed.append(name)
                buf[name]=z
            else: print(name,mismatch_next,test,flush=True)
            del z,view,got,out
        assert "tier61" in allowed and "normal" in allowed
        # Exclude unused, intentionally unwritten padding from replay equality.
        # This slice is a view, never a copy. Consumer retains the original pitch.
        for metric,call in (("down",lambda k:store(d,meta,k)[:,:2048]),
                            ("consume",lambda k:finish(buf[k],k,d,norm)),
                            ("down_to_next",lambda k:finish(store(d,meta,k),k,d,norm))):
            tr,outputs=paired({k:lambda k=k:call(k) for k in allowed},rounds=r["rounds"],burst=args.burst)
            for k,z in outputs.items():
                if metric=="down": assert not mismatch(restore_view(z,k,d),d["down"])
                else: assert all(not mismatch(a,b) for a,b in zip(z,ref,strict=True))
            row[metric]=tr
            del outputs,z
            print("M82",d["call"],metric,tr["median_us"],flush=True)
        r["tests"].append(row)
        save()
        del d,buf,truth,ref
    r["verified"]=True
    save()
