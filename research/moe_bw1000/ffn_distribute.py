"""M210. Opportunistic distributed encoding, no spinning or global barrier.

Each of six 128-column producers publishes its row panel once. Four later
CTAs can independently consume distinct 32-row quarters if and only if all
six writes have landed. The ordinary kernel boundary precedes a bounded
drain for every missed quarter. Timed paths include flags and drain.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl

from bench_five import paired
from portable.swiglu import _swiglu_round_codes
from ffn_width import _body
from ffn_pitch_live import prepare
from ffn_dw_live import pack_checked
from ffn_candidate import project, mapped, restore
from ffn_native import bucket
from ffn_isa import inspect
from moe_next import binary_id
import ffn_ops as ops


@triton.jit
def _quarter(H,C,S,t,j):
    r=j*32+tl.arange(0,32)
    c=tl.arange(0,1024)
    valid=r<(t>>23)
    mask=valid[:,None]&(c[None,:]<768)
    row=(t&65535)+r
    off=row[:,None]*768+c[None,:]
    v=tl.load(H+off,mask,0.,cache_modifier=".cg").to(tl.float32)
    peak=tl.max(tl.abs(v),axis=1)
    step=peak*(1./127.)
    safe=tl.where(step>0.,step,1.)
    inv=1./safe
    q=v*inv[:,None]
    exact=tl.fma(tl.fma(-q,safe[:,None],v),inv[:,None],q)
    tl.store(C+off,_swiglu_round_codes(exact),mask)
    tl.store(S+row,step,valid)


@triton.jit
def _advance(X,W,S,U,O,Packet,H,C,Scale,Done,Lag,MODE:tl.constexpr):
    tile=tl.program_id(0)//6
    j=tl.program_id(0)%6
    t=tl.load(Packet+tile)
    n=t>>23
    if n>0:
        if n>64:
            _body(X,W,S,U,O,H,t,j,True,128,256,64,0,8)
        elif n<=32:
            _body(X,W,S,U,O,H,t,j,True,32,256,64,0,8)
        else:
            _body(X,W,S,U,O,H,t,j,True,64,256,64,0,8)
        if MODE>=1:
            # Complete vector stores in every wave before a single-lane
            # atomic. Every RMW is part of the device-scope release chain.
            inc=tl.inline_asm_elementwise("s_waitcnt vmcnt(0)\n\tv_mov_b32 $0, 1",
                    constraints="=v,v,~{memory}",args=[tile],dtype=tl.int32,
                    is_pure=False,pack=1)
            tl.debug_barrier()
            tl.atomic_add(Done+tile,inc,sem="acq_rel",scope="gpu")
    if MODE==2:
        # Never wait on another CTA. A slower producer simply nominates
        # its rows for the next dispatch. No speculative read of H.
        earlier=tile-tl.load(Lag)
        if (earlier>=0)&(j<4):
            p=tl.load(Packet+earlier)
            if (p>>23)>j*32:
                ready=tl.atomic_add(Done+earlier,0,sem="acquire",scope="gpu")
                if ready==6:
                    _quarter(H,C,Scale,p,j)
                    tl.store(Done+639+earlier*4+j,1)


@triton.jit
def _drain(Packet,H,C,Scale,Done):
    idx=tl.program_id(0)
    tile=idx//4
    j=idx%4
    t=tl.load(Packet+tile)
    flag=tl.load(Done+639+idx)
    if ((t>>23)>j*32)&(flag==0):
        _quarter(H,C,Scale,t,j)


def handoff(d,packet,mode,lag,handles=None,poison=False):
    # No pre-filled product or speculative peak supplied by the caller.
    if mode<0:
        h=project(d,(None,None,packet),"p_u1",handles)
        return h,*ops.encode(h,handles),None
    h=d["x"].new_empty((65536,768),dtype=torch.bfloat16)
    # Other modes call the production encoder, which allocates its own
    # outputs. Do not create a shadow 48 MiB code buffer in these controls.
    c=torch.empty_like(h,dtype=torch.int8) if mode==2 else None
    s=h.new_empty((65536,),dtype=torch.float32) if mode==2 else None
    status=h.new_zeros(639*5,dtype=torch.int32) if mode else None
    if poison:
        h.fill_(float("nan"))
        if mode==2:
            c.fill_(-128)
            s.fill_(float("nan"))
    k=_advance[(639*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],packet,
                        h,c,s,status,lag,mode,num_warps=8,num_stages=2,enable_fp_fusion=False)
    if handles is not None: handles["advance"+str(mode)]=k
    if mode==2:
        t=_drain[(639*4,)](packet,h,c,s,status,num_warps=8,num_stages=1,enable_fp_fusion=False)
        if handles is not None: handles["drain"]=t
    else:
        c,s=ops.encode(h,handles)
    return h,c,s,status


def reads(flags,packet,lag):
    assert flags is not None
    # Tile lengths 0..128. An empty packet and out-of-range quarter may
    # never be reported as complete.
    counts=flags[:639]
    n=packet>>23
    assert torch.equal(counts,(n>0).int()*6)
    mask=flags[639:].reshape(639,4)
    assert torch.all((mask==0)|(mask==1))
    rows=(n[:,None]-32*torch.arange(4,device=n.device)).clamp(0,32)
    present=torch.arange(639,device=n.device)+lag<639
    assert not torch.any((mask!=0)&((rows==0)|(~present[:,None])))
    assert rows.sum().item()==65536
    return int((rows*mask).sum().item())


def study(paths,report,args,load,oracle,check):
    assert args.burst==3
    spec=dict(original=(-1,0),plain=(0,0),stamp=(1,0),drain=(2,640),
              next1=(2,1),inflight8=(2,8),reuse32=(2,32),distant64=(2,64))
    report.update(diagnostic=True,stage="M210",spec=spec,flags_bytes=639*5*4,
                  paired_windows=["gate_encode","from_topk"])
    for path in paths:
        d=load(path)
        a=prepare(d,"p_u1",{})
        a["dw"]=pack_checked(d["dw"],60)
        ref=oracle(d)
        seq=mapped(ops.maps(d["counts"]),"p_u1")
        packet=seq[2]
        reference=ops.gate(d,ops.maps(d["counts"]))
        row=dict(site=d["call"],checks={},early_rows={})
        ptr={}
        published=None
        gaps={key:torch.tensor([v],dtype=torch.int32,device=reference.device)
              for key,(mode,v) in spec.items()}
        def validate(h,c,s):
            assert torch.equal(h.view(torch.int16),reference.view(torch.int16))
            assert torch.equal(c,d["mid"]) and torch.equal(s.view(torch.int32),d["scale"].view(torch.int32))
        for key,(mode,lag) in spec.items():
            coverage=[]
            for _ in range(9 if mode==2 else 1):
                h,c,s,f=handoff(a,packet,mode,gaps[key],ptr,True)
                validate(h,c,s)
                if mode>=1: coverage.append(reads(f,packet,lag))
                if mode==2:
                    if published is None: published=ptr["advance2"]
                    assert ptr["advance2"] is published
            y=restore(c,s,a["dw"],a["dws"],seq,"p_u1",ptr)
            z=ops.merge(y,d["weights"],d["inverse"],d["factor"])
            err=check(d,ref,(c,s,y,z))
            assert err["exact"] and err["ok"]
            row["checks"][key]=err
            if coverage:row["early_rows"][key]=coverage
            if key in ("drain","stamp"): assert sum(coverage)==0
            del h,c,s,y,z,f
        def one(key):
            return handoff(a,packet,spec[key][0],gaps[key])[:3]
        def whole(key):
            order,_,inv,_,_,pack=bucket(d["ids"],2)
            _,c,s,_=handoff(dict(a,order=order),pack,spec[key][0],gaps[key])
            y=restore(c,s,a["dw"],a["dws"],(None,None,pack),"p_u1")
            return ops.merge(y,d["weights"],inv,d["factor"])
        rec,outs=paired({k:lambda k=k:one(k) for k in spec},rounds=report["rounds"],burst=args.burst)
        for key,out in outs.items(): validate(*out)
        del outs,out
        row["gate_encode"]=rec
        rec,outs=paired({k:lambda k=k:whole(k) for k in spec},rounds=report["rounds"],burst=args.burst)
        for key,out in outs.items(): assert torch.equal(out.view(torch.int16),d["out"].view(torch.int16))
        row["from_topk"]=rec
        del outs,out
        print("M210",d["call"],row["gate_encode"]["median_us"],rec["median_us"],flush=True)
        ids={k:binary_id(v) for k,v in ptr.items()}
        from ffn_compiler_ab import code_hash
        codes={k:code_hash(v.asm["hsaco"]) for k,v in ptr.items()}
        assert codes["gate"]==codes["advance0"]
        assert report.setdefault("text",codes)==codes
        if not report["tests"]:
            report["binaries"]=ids
            report["isa"]={k:inspect(v) for k,v in ptr.items()}
        assert ids==report["binaries"]
        row["timed_output_exact"]=True
        report["tests"].append(row)
        del a,d,ref,reference,ptr
    report["verified"]=True
    with Path("ffn-distribute.json").open("x") as f:
        json.dump(report,f,allow_nan=False)
