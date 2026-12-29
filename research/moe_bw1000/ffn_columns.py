"""Carry the earliest Down columns into the ordered 8-expert sum.

M121. Split on complete K64 weight panels. The final norm still sees the
complete 2048 columns. The 1024-wide bridge is BF16 at the *same rounding*
as the single fused kernel. It uses 16 MiB, with no scale or extra codes.
"""
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from bench_five import paired
from ffn_quarter_dw import _quarter, _store4
from ffn_isa import inspect
from ffn_dw_live import pack_checked
from ffn_candidate import mapped
from ffn_place import finish
from mix_norm import _parity_sum
from moe_next import binary_id
import ffn_ops as ops


@triton.jit
def _strip(X,W,S,U,Packet,Y):
    pid=tl.program_id(0)
    t=tl.load(Packet+pid//4)
    j=pid%4
    if (t>>23)>64:
        _quarter(X,W,S,U,Y,t,j,128,16,64)
    elif (t>>23)>32:
        _quarter(X,W,S,U,Y,t,j,64,16,64)
    elif t>0:
        _quarter(X,W,S,U,Y,t,j,32,16,64)


@triton.jit
def _sum(Y,Weight,Order,t,Factor:tl.constexpr):
    rows=8*t+tl.arange(0,8)
    src=tl.load(Order+rows)
    w=tl.load(Weight+rows).to(tl.float32)
    ix=src[:,None]*2048+tl.arange(0,1024)[None,:]
    v=tl.load(Y+ix).to(tl.float32)
    return (_parity_sum(v*w[:,None],1024)*Factor).to(tl.bfloat16)


@triton.jit
def _early(Y,Weight,Order,Part,Factor:tl.constexpr):
    t=tl.program_id(0)
    v=_sum(Y,Weight,Order,t,Factor)
    tl.store(Part+1024*t+tl.arange(0,1024),v)


@triton.jit
def _late(Y,Weight,Order,Part,Residual,Gamma,Skip,Codes,Scales,Factor:tl.constexpr,
          MASK:tl.constexpr):
    t=tl.program_id(0)
    col=tl.arange(0,2048)
    if MASK:
        routes=8*t+tl.arange(0,8)
        src=tl.load(Order+routes)
        w=tl.load(Weight+routes).to(tl.float32)
        val=tl.load(Y+src[:,None]*2048+col[None,:],col[None,:]>=1024,0.).to(tl.float32)
        upper=(_parity_sum(val*w[:,None],2048)*Factor).to(tl.bfloat16)
        lower=tl.load(Part+t*1024+col,col<1024,0.)
        y=tl.where(col<1024,lower,upper).to(tl.float32)
    else:
        left=tl.load(Part+t*1024+tl.arange(0,1024))
        right=_sum(Y+1024,Weight,Order,t,Factor)
        y=tl.reshape(tl.trans(tl.join(left,right)),(2048,)).to(tl.float32)
    off=t*2048+col
    total=y+tl.load(Residual+off).to(tl.float32)
    tl.store(Skip+off,total.to(tl.bfloat16))
    inv=tl.rsqrt(tl.sum(total*total,0)*(1./2048.)+1.e-6)
    unit=(total*inv).to(tl.bfloat16).to(tl.float32)
    value=(unit*tl.load(Gamma+col).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    peak=tl.max(tl.abs(value),0)
    ratio=value*(127./tl.where(peak>0.,peak,1.))
    q=tl.maximum(-127.,tl.minimum(127.,ratio))
    code=((q+12582912.).to(tl.int32,bitcast=True)-0x4b400000).to(tl.int8)
    lo,hi=tl.split(tl.reshape(code.to(tl.uint8,bitcast=True),(1024,2)))
    packed=lo.to(tl.uint16)|(hi.to(tl.uint16)<<8)
    word=tl.arange(0,1024)
    dest=(((t//256)*32+word//32)*256+t%256)*32+word%32
    tl.store(Codes.to(tl.pointer_type(tl.uint16))+dest,packed,cache_modifier=".cs")
    tl.store(Scales+t,peak*(1./127.))


def edges(d,w,packet,kind,stream,ptr=None,check=False):
    def save(name,handle):
        if ptr is not None:
            assert ptr.setdefault(name,handle) is handle
    y=torch.empty_like(d["down"])
    if check: y.fill_(float("nan"))
    main=torch.cuda.current_stream()
    args=dict(num_warps=8,num_stages=2,sched_latency="mmac5-ds10",enable_fp_fusion=False)
    c,s,u=d["mid"],d["scale"],d["dws"]
    def project(b):
        save("half",_strip[(639*4,)](c,w.view(-1)[b*768:],s,u.view(-1)[b:],packet,
                                     y.view(-1)[b:],**args))
    if kind=="control":
        save("full",_store4[(639*8,)](c,w,s,u,packet,y,16,64,**args))
    else: project(0)
    if kind in ("control","halves"):
        if kind=="halves": project(1024)
        return (y,*finish(y,"tier61",d,True,ptr))
    prefix=y.new_empty((8192,1024))
    def reduce():
        save("early",_early[(8192,)](y,d["weights"],d["inverse"],prefix,d["factor"],
                     num_warps=4,num_stages=1,enable_fp_fusion=False))
    if kind.startswith("concurrent"):
        stream.wait_stream(main)
        with torch.cuda.stream(stream): reduce()
        project(1024)
        main.wait_stream(stream)
    elif kind.startswith("reverse"):
        stream.wait_stream(main)
        with torch.cuda.stream(stream): project(1024)
        reduce()
        main.wait_stream(stream)
    else:
        reduce()
        project(1024)
    skip=torch.empty_like(d["out"])
    codes=torch.empty_like(skip,dtype=torch.int8)
    scales=y.new_empty((8192,),dtype=torch.float32)
    mask=kind.endswith("mask")
    save("late"+str(mask),_late[(8192,)](y,d["weights"],d["inverse"],prefix,
          d["skip"],d["next_gamma"],skip,codes,scales,d["factor"],mask,
          num_warps=4,num_stages=1,enable_fp_fusion=False))
    return y,skip,codes,scales


def study(paths,r,args,load):
    from ffn_bits import reference
    side=torch.cuda.Stream()
    modes=["control","halves","serial","concurrent","reverse","serial_mask","concurrent_mask"]
    r.update(bridge_bytes=8192*1024*2,diagnostic=True,control="control",layout=60)
    def write(): Path("ffn-columns.json").write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        if "next_gamma" not in d:
            assert d["call"]==191
            continue
        # Includes an independent integer contraction of all expert rows.
        reference(d)
        w=pack_checked(d["dw"],60)
        packet=mapped(ops.maps(d["counts"]),"pd16")[2]
        base=(d["down"],*finish(d["down"],"tier61",d,True))
        def changes(got):
            return [int((a.view(torch.uint8)!=b.view(torch.uint8)).sum())
                    for a,b in zip(got,base,strict=True)]
        row=dict(site=d["call"],checks={})
        for arm in modes:
            ptr={}
            val=edges(d,w,packet,arm,side,ptr,True)
            row["checks"][arm]=changes(val)
            assert row["checks"][arm][0]==0
            for name,k in ptr.items():
                tag=binary_id(k)
                assert r["binaries"].setdefault(name,tag)==tag
                if tag["sha256"] not in r["isa"]: r["isa"][tag["sha256"]]=inspect(k)
            del val
        print("bridge",d["call"],row["checks"],flush=True)
        eligible=[n for n in modes if not any(row["checks"][n])]
        assert {"control","halves"}<=set(eligible)
        trial,outputs=paired({arm:lambda k=arm:edges(d,w,packet,k,side) for arm in eligible},
                             rounds=r["rounds"],burst=args.burst)
        for arm,out in outputs.items(): assert not any(changes(out)),arm
        del out,outputs
        row["down_through_next_norm"]=trial
        r["tests"].append(row)
        print("through_norm",d["call"],trial["median_us"],flush=True)
        write()
    assert len(r["tests"])==3
    r["verified"]=True
    write()
