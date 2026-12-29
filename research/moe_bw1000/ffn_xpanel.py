"""M63. Permute only the physical INT8 storage of 8192 tokens.
Gate reads the same 65536 rows in the same order, keeping the p16 weights.
"""
import json
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench_five import paired
from moe_next import binary_id
from ffn_isa import inspect
from ffn_width import _wide
from ffn_candidate import mapped
import ffn_ops as ops


@triton.jit
def _panel(X,Y,R:tl.constexpr):
    v=tl.program_id(0)*2048+tl.arange(0,2048)
    if R==0:
        p=v//2048*2112+v%2048
    else:
        p=v//(2048*R)*(2048*R)+v%2048//64*(64*R)+v//2048%R*64+v%64
    tl.store(Y+p,tl.load(X+v))


def convert(x,r,ptr=None):
    if r==1:
        return x
    y=x.new_empty((8192,2112 if r==0 else 2048))
    o=_panel[(8192,)](x,y,r,num_warps=4)
    if ptr is not None: ptr["convert"]=o
    return y


def project(x,d,packet,r,ptr=None):
    y=x.new_empty((65536,768),dtype=torch.bfloat16)
    o=_wide[(ops.TILES*6,)](x,d["w"],d["xs"],d["ws"],d["order"],packet,
                            y,True,False,64,False,r,num_warps=8,num_stages=2,
                            enable_fp_fusion=False)
    if ptr is not None: ptr["gate"]=o
    return y


def study(paths,r,args,load):
    r.update(diagnostic=True,meaning="Same p16n, 128x256 K64, same routes, token panels varying on K, same outputs.")
    for path in paths:
        d=load(path)
        x=d["x"]
        assert x.is_contiguous() and x.shape==(8192,2048) and x.dtype==torch.int8
        ref=ops.maps(d["counts"])
        word=mapped(ref,"wide61")[2]
        expected=ops.gate(d,ref).view(torch.int16)
        row=dict(site=d["call"],checks={})
        for include in (False,True):
            fs={}
            for label,group in [("row",1),("pad64",0),("r16",16),("r128",128),("r8192",8192)]:
                ptr={}
                v=convert(x,group,ptr)
                verify=(v[:,:2048] if not group else
                        v.view(8192//group,32,group,64).transpose(1,2).reshape(8192,2048))
                assert torch.equal(x,verify)
                h=project(v,d,word,group,ptr)
                assert torch.equal(h.view(torch.int16),expected),label
                for name,k in ptr.items():
                    digest=binary_id(k)
                    assert r["binaries"].setdefault(label+"_"+name,digest)==digest
                    if digest["sha256"] not in r["isa"]: r["isa"][digest["sha256"]]=inspect(k)
                if include:
                    fs[label]=lambda g=group:project(convert(x,g),d,word,g)
                else:
                    fs[label]=lambda g=group,w=v:project(w,d,word,g)
                del h,verify,v
            t,raw=paired(fs,rounds=r["rounds"],burst=args.burst)
            assert all(torch.equal(h.view(torch.int16),expected) for h in raw.values())
            name="convert_gate" if include else "gate"
            row[name]=t
            print("M63",d["call"],name,t["median_us"],flush=True)
            del fs,raw
        row["checks"]=dict(exact=True,gate=expected.numel(),codes=x.numel())
        r["tests"].append(row)
        del d,expected,x
    r["verified"]=True
    Path("ffn-xpanel.json").write_text(json.dumps(r,allow_nan=False)+"\n")
