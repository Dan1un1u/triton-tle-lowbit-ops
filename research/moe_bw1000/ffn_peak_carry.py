"""M217/M218. Delay the publication of a 128-column expert product.

All oracle variants are isolated in this replay module. The non-oracle
options never access an input scale for the product. Each of six groups
reports its own maxima before testing whether all six groups have retired
their writes. There is one try, no grid barrier and no spin loop.
"""
from pathlib import Path
import json

import torch
import triton
import triton.language as tl

from bench_five import paired
from portable.swiglu import _swiglu_round_codes
from ffn_round import _bf,_inv
from ffn_pitch_live import prepare
from ffn_dw_live import pack_checked
from ffn_candidate import project, mapped, restore
from ffn_native import bucket
from ffn_isa import inspect
from moe_next import binary_id
import ffn_ops as ops


@triton.jit
def _product(X,W,S,U,O,t,j,M:tl.constexpr):
    r=tl.arange(0,M)
    n=t>>23
    e=(t>>16)&127
    ix=tl.load(O+(t&65535)+r,r<n,0).to(tl.int32)//8
    col=j*256+tl.arange(0,256)
    k=tl.arange(0,64)
    x=X+ix[:,None]*2112+k[None,:]
    w=W+e*1536*2048+((col//16)*32768+(col%16)*64)[None,:]+k[:,None]
    a=tl.zeros((M,256),tl.int32)
    for p in range(0,2048,64):
        a=tl.dot(tl.load(x+p),tl.load(w+p*16),a,out_dtype=tl.int32)
    sx=tl.load(S+ix)
    sw=tl.load(U+e*1536+col)
    v=_bf(a.to(tl.float32)*sx[:,None]*sw[None,:],True).to(tl.float32)
    gate,up=tl.split(tl.trans(tl.reshape(v,(M,2,128)),(0,2,1)))
    return _bf(gate*up*_inv(gate,S,8),True)


@triton.jit
def _send(H,Peaks,Done,tile,t,j,M:tl.constexpr,CHANNEL:tl.constexpr):
    # CHANNEL 1: raw producer cost, no completion announcement.
    # 2: separate peaks. 3: atomic maximum, one device int per actual row.
    if CHANNEL>0:
        r=tl.arange(0,M)
        rows=(t&65535)+r
        mask=r<(t>>23)
        p=tl.max(tl.abs(H.to(tl.float32)),axis=1)
        if CHANNEL==3:
            tl.atomic_max(Peaks+rows,p.to(tl.int32,bitcast=True),mask,sem="relaxed",scope="gpu")
        else:
            tl.store(Peaks+65536*j+rows,p,mask)
        if CHANNEL>=2:
            # Retire every wave's writes before one lane publishes the CTA.
            inc=tl.inline_asm_elementwise("s_waitcnt vmcnt(0)\n\tv_mov_b32 $0, 1",
                constraints="=v,v,~{memory}",args=[tile],dtype=tl.int32,is_pure=False,pack=1)
            tl.debug_barrier()
            tl.atomic_add(Done+tile,inc,sem="acq_rel",scope="gpu")


@triton.jit
def _quant(h,Y,steps,t,j,M:tl.constexpr):
    r=tl.arange(0,M)
    row=(t&65535)+r
    safe=tl.where(steps>0.,steps,1.)
    inv=1./safe
    v=h.to(tl.float32)
    z=v*inv[:,None]
    q=tl.fma(tl.fma(-z,safe[:,None],v),inv[:,None],z)
    col=j*128+tl.arange(0,128)
    tl.store(Y+row[:,None]*768+col[None,:],_swiglu_round_codes(q),r[:,None]<(t>>23))


@triton.jit
def _load_scale(Peaks,t,M:tl.constexpr,CHANNEL:tl.constexpr):
    rows=(t&65535)+tl.arange(0,M)
    valid=tl.arange(0,M)<(t>>23)
    if CHANNEL==3:
        # Zero and finite positive magnitudes have monotone signed bit patterns.
        bits=tl.load(Peaks+rows,valid,0,cache_modifier=".cg")
        peak=bits.to(tl.float32,bitcast=True)
    else:
        peak=tl.load(Peaks+rows,valid,0.,cache_modifier=".cg")
        for i in tl.static_range(1,6):
            x=tl.load(Peaks+rows+i*65536,valid,0.,cache_modifier=".cg")
            peak=tl.maximum(peak,x)
    return peak*(1./127.)


@triton.jit
def _finish(h,H,Y,Steps,Peaks,Done,tile,t,j,M:tl.constexpr,CHANNEL:tl.constexpr,
            ORACLE:tl.constexpr,DRAIN:tl.constexpr):
    r=tl.arange(0,M)
    row=(t&65535)+r
    if ORACLE:
        step=tl.load(Steps+row,r<(t>>23),0.)
        _quant(h,Y,step,t,j,M)
    else:
        if DRAIN:
            ready=0
        else:
            ready=tl.atomic_add(Done+tile,0,sem="acquire",scope="gpu")
        if ready==6:
            step=_load_scale(Peaks,t,M,CHANNEL)
            _quant(h,Y,step,t,j,M)
            if j==0:
                tl.store(Steps+row,step,r<(t>>23))
            tl.store(Done+639+6*tile+j,1)
        else:
            col=j*128+tl.arange(0,128)
            tl.store(H+row[:,None]*768+col[None,:],h,r[:,None]<(t>>23))


@triton.jit
def _direct_panel(X,W,S,U,O,H,Y,Steps,Peaks,Done,tile,t,j,M:tl.constexpr,
                  CHANNEL:tl.constexpr,ORACLE:tl.constexpr,DRAIN:tl.constexpr):
    h=_product(X,W,S,U,O,t,j,M)
    _send(h,Peaks,Done,tile,t,j,M,CHANNEL)
    _finish(h,H,Y,Steps,Peaks,Done,tile,t,j,M,CHANNEL,ORACLE,DRAIN)


@triton.jit
def _direct(X,W,S,U,O,P,H,Y,Steps,Peaks,Done,CHANNEL:tl.constexpr,ORACLE:tl.constexpr,
            DRAIN:tl.constexpr,FULL:tl.constexpr):
    i=tl.program_id(0)
    tile=i//6
    j=i%6
    t=tl.load(P+tile)
    n=t>>23
    if n>0:
        if FULL:
            _direct_panel(X,W,S,U,O,H,Y,Steps,Peaks,Done,tile,t,j,128,CHANNEL,ORACLE,DRAIN)
        else:
            if n>64:
                _direct_panel(X,W,S,U,O,H,Y,Steps,Peaks,Done,tile,t,j,128,CHANNEL,ORACLE,DRAIN)
            elif n<=32:
                _direct_panel(X,W,S,U,O,H,Y,Steps,Peaks,Done,tile,t,j,32,CHANNEL,ORACLE,DRAIN)
            else:
                _direct_panel(X,W,S,U,O,H,Y,Steps,Peaks,Done,tile,t,j,64,CHANNEL,ORACLE,DRAIN)


@triton.jit
def _retain(X,W,S,U,O,P,H,Y,Steps,Peaks,Done,CHANNEL:tl.constexpr,ORACLE:tl.constexpr,
            HOLD:tl.constexpr):
    i=tl.program_id(0)
    stride=tl.num_programs(0)//6
    j=i%6
    prev=0
    prev_tile=0
    pending=tl.full((128,128),0.,tl.bfloat16)
    # A finite amount of useful work separates the publication from the
    # test. No ordering is assumed between producers of adjacent stripes.
    for tile in tl.range(i//6,639,stride,num_stages=1,loop_unroll_factor=1,disable_licm=True):
        t=tl.load(P+tile)
        if (t>>23)>0:
            h=_product(X,W,S,U,O,t,j,128)
            _send(h,Peaks,Done,tile,t,j,128,CHANNEL)
            if HOLD:
                if (prev>>23)>0:
                    _finish(pending,H,Y,Steps,Peaks,Done,prev_tile,prev,j,128,CHANNEL,ORACLE,False)
                pending=h
                prev=t
                prev_tile=tile
            else:
                _finish(h,H,Y,Steps,Peaks,Done,tile,t,j,128,CHANNEL,ORACLE,False)
    if HOLD:
        if (prev>>23)>0:
            _finish(pending,H,Y,Steps,Peaks,Done,prev_tile,prev,j,128,CHANNEL,ORACLE,False)


@triton.jit
def _repair(P,H,Y,Steps,Peaks,Done,CHANNEL:tl.constexpr):
    i=tl.program_id(0)
    t=tl.load(P+i//6)
    j=i%6
    if ((t>>23)>0)&(tl.load(Done+639+i)==0):
        r=tl.arange(0,128)
        c=j*128+tl.arange(0,128)
        row=(t&65535)+r
        step=_load_scale(Peaks,t,128,CHANNEL)
        h=tl.load(H+row[:,None]*768+c[None,:],r[:,None]<(t>>23),0.)
        _quant(h,Y,step,t,j,128)
        if j==0:
            tl.store(Steps+row,step,r<(t>>23))

# entry point, peak exchange, persistent width in 128-row tiles.
# "base" and "issue" are real deployed-control schedules. A known step
# is intentionally free in the five producer-only diagnostic cases.
DIRECT={
    "base":("base",0,0), "issue":("issue",0,0),
    "known":("oracle",0,0), "peak":("oracle",1,0), "signal":("oracle",2,0),
    "atomic":("oracle",3,0), "padded":("padded",0,0),
    "serial":("loop",0,32), "keep":("hold",0,32),
}
ACTIVE={
    "base":("base",0,0), "issue":("issue",0,0),
    "repair":("repair",2,0), "try":("try",2,0), "try_atomic":("try",3,0),
    "now":("now",2,32),"late":("late",2,32),"late_atomic":("late",3,32),
}
KNOWN=("oracle","padded","loop","hold")

# M234. Negative width denotes reserved LDS in KiB, not persistent iteration.
LIMITED={**{k:ACTIVE[k] for k in ("base","issue")},
         **{f"{name}_{size}":(*ACTIVE[name][:2],-size)
            for name in ("repair","try","try_atomic") for size in (32,36)}}
_controlled={}


def _replay(params,kind,amount):
    from ffn_residency import Program
    assert amount in (32768,36864) and len(params)==13 and not params[-1]
    key=kind+str(params[-2])
    if key not in _controlled:
        assert not torch.cuda.is_current_stream_capturing()
        k=_direct.warmup(*params,kind=="repair",False,grid=(639*6,),
                         num_warps=8,num_stages=2,enable_fp_fusion=False)
        assert k.metadata.shared==32768
        k[(639*6,)]  # resolve the original kernel handle for the resource audit
        mod=Program(k,639*6,(),())
        _controlled[key]=mod,{n:mod.launch(n) for n in (32768,36864)}
    mod,runs=_controlled[key]
    assert not mod.inputs and len(params[:-2])==11
    mod.inputs=params[:-2]
    try:
        assert all(isinstance(v,torch.Tensor) and v.is_cuda and v.is_contiguous()
                   for v in mod.inputs[1:])
        assert mod.inputs[0].is_cuda and mod.inputs[0].stride()==(2112,1)
        runs[amount]()
    finally:
        mod.inputs=()
    return mod.handle


def exchange(a,packet,choice,handles=None,poison=False):
    kind,channel,width=choice
    if kind in ("base","issue"):
        rec={}
        h=project(a,(None,None,packet),"p_u1" if kind=="base" else "p_issue",rec)
        if handles is not None: handles[kind]=rec["gate"]
        c,s=ops.encode(h,handles)
        return c,s,None,None,h
    if kind in ("all128","one","local","joint"):
        from ffn_fold_gate import packed
        return packed(a,packet,kind,handles,poison)
    oracle=kind in KNOWN
    c=torch.empty_like(a["mid"])
    s=a["scale"] if oracle else torch.empty_like(a["scale"])
    h=None if oracle else torch.empty_like(c,dtype=torch.bfloat16)
    peaks=None
    if channel==3: peaks=c.new_zeros(65536,dtype=torch.int32)
    elif channel: peaks=c.new_empty((6,65536),dtype=torch.float32)
    mark=c.new_zeros(639*7,dtype=torch.int32) if channel>=2 else None
    if poison:
        c.fill_(-128)
        if h is not None:
            h.fill_(float("nan"))
            s.fill_(float("nan"))
        if peaks is not None and channel!=3: peaks.fill_(float("nan"))
    params=(a["x"],a["w"],a["xs"],a["ws"],a["order"],packet,h,c,s,peaks,mark,
            channel,oracle)
    if width<0:
        head=_replay(params,kind,-width*1024)
    elif width:
        head=_retain[(width*6,)](*params,kind in ("hold","late"),
                               num_warps=8,num_stages=2,enable_fp_fusion=False)
    else:
        head=_direct[(639*6,)](*params,kind=="repair",kind=="padded",
                              num_warps=8,num_stages=2,enable_fp_fusion=False)
    if handles is not None: handles[kind+str(channel)]=head
    if not oracle:
        tail=_repair[(639*6,)](packet,h,c,s,peaks,mark,channel,
                             num_warps=8,num_stages=1,enable_fp_fusion=False)
        if handles is not None: handles["repair_tail"+str(channel)]=tail
    return c,s,peaks,mark,h

def audit(data,packet,ref,choice,out,poison=False):
    kind,channel,width=choice
    c,s,peak,mark,h=out
    assert torch.equal(c,data["mid"]) and torch.equal(s.view(torch.int32),data["scale"].view(torch.int32))
    if kind in ("base","issue","all128","one"):
        assert torch.equal(h.view(torch.int16),ref.view(torch.int16))
        return 0
    if kind in ("local","joint"):
        assert h is None and peak is None and mark is None
        return 65536*6
    if channel:
        if channel==3:
            assert torch.equal(peak.view(torch.float32),ref.abs().amax(dim=1).float())
        else:
            local=ref.view(65536,6,128).abs().amax(dim=2).float()
            assert torch.equal(peak.t(),local)
    if channel<2: return 0
    n=packet>>23
    assert torch.equal(mark[:639],(n>0).int()*6)
    got=mark[639:].reshape(639,6)
    assert torch.all((got==0)|(got==1)) and torch.all(got[n==0]==0)
    assert n.sum().item()==65536
    if kind in KNOWN or kind=="repair":assert not got.any()
    if kind not in KNOWN and poison:
        # The fallback must cover exactly those raw panels whose producers
        # failed the one-shot acquire. No stale allocator contents qualify.
        ids=torch.repeat_interleave(torch.arange(639,device=n.device),n,output_size=65536)
        assert torch.equal((packet[n>0]&65535),(n.cumsum(0)-n)[n>0])
        ready=got[ids].bool()
        z=h.reshape(65536,6,128)
        assert torch.isnan(z[ready]).all()
        assert torch.equal(z[~ready].view(torch.int16),ref.reshape_as(z)[~ready].view(torch.int16))
    return int((n[:,None]*got).sum().item())


def study(paths,report,args,load,oracle,check):
    from ffn_compiler_ab import code_hash
    from ffn_issue_live import TWO_SLOT,CONTROL
    assert args.burst==3
    active=args.peak_carry in ("real","residency")
    owner=args.peak_carry=="owner"
    spec=ACTIVE if active else DIRECT
    if owner:
        from ffn_fold_gate import OWNER
        spec=OWNER
    limited=args.peak_carry=="residency"
    if limited: spec=LIMITED
    if active: assert not any(c[0] in KNOWN for c in spec.values())
    report.update(diagnostic=True,stage="M234" if limited else "M221" if owner else "M218" if active else "M217",spec=spec,
                  oracle_only=[n for n,v in spec.items() if v[0] in KNOWN],
                  possible_panel_rows=65536*6,paired_windows=["gate_encode","from_topk"])
    for path in paths:
        d=load(path)
        a=prepare(d,"p_u1",{})
        a["dw"]=pack_checked(d["dw"],60)
        ref=oracle(d)
        seq=mapped(ops.maps(d["counts"]),"p_u1")
        packet=seq[2]
        product=ops.gate(d,ops.maps(d["counts"]))
        row=dict(site=d["call"],checks={},kept={},replay_kept={},memory_bytes={})
        ptr={}
        for key,cfg in spec.items():
            vals=[]
            repeat=(active and cfg[1]) or (owner and key not in ("base","issue"))
            for _ in range(7 if repeat else 1):
                out=exchange(a,packet,cfg,ptr,True)
                vals.append(audit(d,packet,product,cfg,out,True))
                row["memory_bytes"][key]=sum(v.element_size()*v.numel() for v in out if v is not None)
                c,s=out[:2]
                del out
            if repeat:
                graph=torch.cuda.CUDAGraph()
                torch.cuda.synchronize()
                with torch.cuda.graph(graph):
                    replay=exchange(a,packet,cfg,poison=True)
                row["replay_kept"][key]=[]
                for _ in range(5):
                    graph.replay()
                    torch.cuda.synchronize()
                    row["replay_kept"][key].append(audit(d,packet,product,cfg,replay,True))
                del graph,replay
            y=restore(c,s,a["dw"],a["dws"],seq,"p_u1",ptr)
            z=ops.merge(y,d["weights"],d["inverse"],d["factor"])
            err=check(d,ref,(c,s,y,z))
            assert err["exact"] and err["ok"],(key,err)
            row["checks"][key]=err
            row["kept"][key]=vals
            del c,s,y,z
        def one(key): return exchange(a,packet,spec[key])[:2]
        def whole(key):
            order,_,inv,_,_,pack=bucket(d["ids"],2)
            c,s=exchange(dict(a,order=order),pack,spec[key])[:2]
            y=restore(c,s,a["dw"],a["dws"],(None,None,pack),"p_u1")
            return ops.merge(y,d["weights"],inv,d["factor"])
        rec,outs=paired({k:lambda k=k:one(k) for k in spec},rounds=report["rounds"],burst=args.burst)
        for key,o in outs.items():
            assert torch.equal(o[0],d["mid"]) and torch.equal(o[1],d["scale"]),key
        del outs,o
        row["gate_encode"]=rec
        rec,outs=paired({k:lambda k=k:whole(k) for k in spec},rounds=report["rounds"],burst=args.burst)
        for key,o in outs.items(): assert torch.equal(o.view(torch.int16),d["out"].view(torch.int16)),key
        row["from_topk"]=rec
        del outs,o
        print(report["stage"],d["call"],row["gate_encode"]["median_us"],rec["median_us"],flush=True)
        ids={k:binary_id(v) for k,v in ptr.items()}
        codes={k:code_hash(v.asm["hsaco"]) for k,v in ptr.items()}
        assert codes["base"]==CONTROL and codes["issue"]==TWO_SLOT
        assert report.setdefault("text",codes)==codes
        if not report["tests"]:
            report["binaries"]=ids
            report["isa"]={k:inspect(v) for k,v in ptr.items()}
        assert ids==report["binaries"]
        row["timed_output_exact"]=True
        report["tests"].append(row)
        del a,d,ref,product,ptr
    if limited:
        assert set(_controlled)=={"repair2","try2","try3"}
        report["active_limits"]={}
        for name,(mod,_) in _controlled.items():
            assert binary_id(mod.handle)==report["binaries"][name]
            report["active_limits"][name]=mod.limits
            mod.close()
        _controlled.clear()
    report["verified"]=True
    with Path("ffn-peak-carry.json").open("x") as f:
        json.dump(report,f,allow_nan=False)
