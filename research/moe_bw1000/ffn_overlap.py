"""M120. Split at a complete row tile, cross a bandwidth-bound handoff with MMAC.

The dynamic row boundary stays on the device. Every Gate tile produces
all 768 channels with the original six CTAs. Two streams enumerate
independent tiles; nobody polls a flag or waits inside a kernel.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench_five import paired
from ffn_width import _wide
from ffn_quarter_dw import _store4
from ffn_one_scale import _insert
from ffn_native import bucket
from ffn_dw_live import pack_checked
from ffn_pitch_live import prepare
from ffn_candidate import mapped
from ffn_shared_dw import LAYOUTS
from ffn_isa import inspect
from moe_next import binary_id
import ffn_ops as ops


@triton.jit
def _between(H,C,S,T,CUT:tl.constexpr,SECOND:tl.constexpr):
    boundary=tl.load(T+CUT)&65535
    begin=boundary if SECOND else 0
    end=65536 if SECOND else boundary
    start=begin+tl.program_id(0)*16
    if start<end:
        row=start+tl.arange(0,16)
        col=tl.arange(0,1024)
        active=row<end
        mask=active[:,None]&(col[None,:]<768)
        ix=row[:,None]*768+col[None,:]
        h=tl.load(H+ix,mask,0.).to(tl.float32)
        scale=tl.max(tl.abs(h),axis=1)*(1./127.)
        safe=tl.where(scale>0.,scale,1.)
        tl.store(C+ix,_insert(h,safe,1./safe),mask)
        tl.store(S+row,scale,active)


def run(d,maps,variant,side,cut,ptr=None,poison=False,h0=None,partial=False):
    assert 0<cut<512 and cut%4==0
    pkt=maps[2]
    assert tuple(pkt.shape)==(639,) and d["x"].stride()==(2112,1)
    assert d["dw"]._ffn_panel_mode==60
    h=h0 if h0 is not None else d["x"].new_empty((65536,768),dtype=torch.bfloat16)
    y=h.new_empty((65536,2048)) if not partial else None
    tiled=variant not in ("single","two_gate","two_down","two_matrix")
    if tiled:
        c=h.new_empty(h.shape,dtype=torch.int8)
        s=h.new_empty((65536,),dtype=torch.float32)
        if poison:
            c.fill_(-128)
            s.fill_(float("nan"))
    if poison and h0 is None: h.fill_(float("nan"))
    if poison and y is not None: y.fill_(float("nan"))
    main=torch.cuda.current_stream()
    assert main!=side

    def stamp(name,obj):
        if ptr is not None: assert ptr.setdefault(name,obj) is obj

    def gate(start,tiles):
        if h0 is None:
            k=_wide[(tiles*6,)](d["x"],d["w"],d["xs"],d["ws"],d["order"],
                             pkt[start:],h,True,False,64,True,0,
                             num_warps=8,num_stages=2,enable_fp_fusion=False)
            stamp("gate",k)

    def encode(second):
        k=_between[((639-cut if second else cut)*8,)](
            h,c,s,pkt,cut,second,num_warps=4,num_stages=1,enable_fp_fusion=False)
        stamp("encode"+str(int(second)),k)

    def down(start,tiles):
        k=_store4[(tiles*8,)](c,d["dw"],s,d["dws"],pkt[start:],y,16,64,
                            num_warps=8,num_stages=2,enable_fp_fusion=False,sched_latency="mmac5-ds10")
        stamp("down",k)

    def split_down():
        down(0,cut)
        down(cut,639-cut)

    if not tiled:
        if variant in ("two_gate","two_matrix"):
            gate(0,cut)
            gate(cut,639-cut)
        else:
            gate(0,639)
        c,s=ops.encode(h,ptr)
        if not partial:
            if variant in ("two_down","two_matrix"): split_down()
            else: down(0,639)
    else:
        gate(0,cut)
        if variant in ("first","both"):
            side.wait_stream(main)
            with torch.cuda.stream(side): encode(False)
            gate(cut,639-cut)
            main.wait_stream(side)
        else:
            gate(cut,639-cut)
            encode(False)
        if not partial and variant in ("second","both"):
            side.wait_stream(main)
            with torch.cuda.stream(side): encode(True)
            down(0,cut)
            main.wait_stream(side)
            down(cut,639-cut)
        else:
            encode(True)
            if not partial: split_down()
    return (c,s,h) if partial else (c,s,y)


def study(paths,r,args,load,oracle,check):
    cut=args.overlap
    side=torch.cuda.Stream()
    keys=["single","two_gate","two_down","two_matrix","serial","first","second","both"]
    r.update(control="single",pipeline=keys,cut=cut,diagnostic=True,layout=LAYOUTS[60])
    f=Path("ffn-overlap.json")
    def save(): f.write_text(json.dumps(r,allow_nan=False)+"\n")
    for path in paths:
        d=load(path)
        ref=oracle(d)
        base=ops.maps(d["counts"])
        prod=ops.gate(d,base)
        meta=mapped(base,"pd16")
        a=prepare(d,"pd16",{})
        a["dw"]=pack_checked(d["dw"],60)
        index=int(meta[2][cut].item())&65535
        assert 0<index<=cut*128 and 65536-index<=(639-cut)*128
        entry=dict(site=d["call"],split=index,checks={})
        def complete(key,ptr=None,poison=False):
            order,_,inv,*maps=bucket(d["ids"],2)
            c,s,y=run(dict(a,order=order),maps,key,side,cut,ptr,poison)
            return c,s,y,ops.merge(y,d["weights"],inv,d["factor"])

        def exact(out):
            for v,w in zip(out,(d["mid"],d["scale"],prod),strict=True):
                assert torch.equal(v.view(torch.uint8),w.view(torch.uint8))

        for key in keys:
            ptr={}
            out=complete(key,ptr,True)
            result=check(d,ref,out)
            assert result["exact"] and result["ok"],(key,result)
            entry["checks"][key]=result
            exact(run(a,meta,key,side,cut,poison=True,partial=True))
            for label,k in ptr.items():
                fingerprint=binary_id(k)
                assert r["binaries"].setdefault(label,fingerprint)==fingerprint
                digest=fingerprint["sha256"]
                if digest not in r["isa"]: r["isa"][digest]=inspect(k)
            del out
        for metric,subset in (("encode",["single","serial"]),
                              ("gate_encode",["single","two_gate","serial","first"]),
                              ("from_topk",keys)):
            def compute(k):
                if metric=="from_topk": return complete(k)
                return run(a,meta,k,side,cut,h0=prod if metric=="encode" else None,partial=True)
            times,results=paired({k:lambda key=k:compute(key) for k in subset},
                                 rounds=r["rounds"],burst=args.burst)
            for k,out in results.items():
                if metric=="from_topk":
                    assert check(d,ref,out)==entry["checks"][k]
                else:
                    exact(out)
            entry[metric]=times
            print("overlap",d["call"],metric,times["median_us"],flush=True)
            del results,out
        r["tests"].append(entry)
        save()
        del a,d,ref,prod
    r["verified"]=True
    save()
