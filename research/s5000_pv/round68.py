"""S5000 quotient audit. No model tensors or source data in the report."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_musa
import triton
import triton.language as tl

from graph import read
from vendor_ab import quantize_prefill_qkv
from post_writer68 import refined_div,quantize_post
from backends.mthreads_s5000.activation_quant import _round_int8_rne as legacy_code
from post_writer68 import _round_int8_rne as new_code
from contract_suite import save


@triton.jit
def division_probe(X,S,D,R,A,B,N:tl.constexpr):
    off=tl.program_id(0)*256+tl.arange(0,256)
    v=tl.load(X+off,off<N,0.).to(tl.float32)
    s=tl.load(S+off,off<N,1.).to(tl.float32)
    tl.store(D+off,tl.div_rn(v,s),off<N)
    tl.store(R+off,refined_div(v,s),off<N)
    tl.store(A+off,legacy_code(v,s),off<N)
    tl.store(B+off,new_code(v,s),off<N)


def probe():
    # All BF16 significand pairs with peak in [1,2). For gaps >= 9
    # even the largest positive ratio here rounds to integer zero.
    t=torch.arange(128,256,dtype=torch.float32)/128
    m,x,k=torch.meshgrid(t,t,torch.arange(9,dtype=torch.float32),indexing="ij")
    x=x*torch.exp2(-k)
    valid=x<=m
    v=torch.cat([x[valid],-x[valid]])
    s=m[valid].repeat(2)*(1./127.)
    assert torch.equal(v,v.bfloat16().float())
    div=v/s
    rounded=div.round().clamp(-127,127).to(torch.int8)
    args=[v.bfloat16(),s,torch.empty_like(s),torch.empty_like(s),torch.empty_like(rounded),torch.empty_like(rounded)]
    args=[a.to("musa") for a in args]
    k=division_probe[(triton.cdiv(len(v),256),)](*args,len(v),num_warps=4)
    d,r,old,new=[a.cpu() for a in args[2:]]
    def check(a,z):
        miss=z!=rounded
        ix=torch.where(miss)[0][:4]
        return dict(div_difference=int((a!=div).sum()),codes_difference=int(miss.sum()),
                    max_ulp=int((a.view(torch.int32)-div.view(torch.int32)).abs().max()),
                    formula_disagrees=int((z!=a.round().clamp(-127,127).to(torch.int8)).sum()),
                    ties_among_missed=int((miss & (div-div.floor()==.5)).sum()),
                    examples=[dict(value=float(v[j]),scale=float(s[j]),quotient=float(div[j]),
                                actual=float(a[j]),code=int(z[j]),expected=int(rounded[j])) for j in ix])
    ir={}
    for tag in ("ttir","ttgir","llir"):
        if tag in k.asm:
            data=str(k.asm[tag])
            ir[tag]={word:data.count(word) for word in ("precise_divf","fdiv float","llvm.fma","arith.divf")}
            ir[tag]["sha"]=hashlib.sha256(data.encode()).hexdigest()
    return dict(gpu=os.environ["PV_GPU"],n=len(v),legacy=check(d,old),refined=check(r,new),ir=ir,
                triton=triton.__version__,source=hashlib.sha256(Path("post_writer68.py").read_bytes()).hexdigest())


def real(case,folder):
    ctx,layer=case["context"],case["layer"]
    q,k,v,table,*_=read(ctx,layer)
    dev=q.codes.device
    post=torch.load(folder/case["key"]/("r44" if case["kind"]=="pv" else "matched")/"post.pt",
                    weights_only=True,map_location="cpu")
    inputs=[post[tag].to(dev) for tag in "qkv"]
    idx=table[0,ctx//64-128:ctx//64].long()
    p=torch.arange(ctx-8192,ctx,dtype=torch.long,device=dev)
    slots=table[0].index_select(0,p//64).long()*64+p%64
    def result(t):
        return [(getattr(z,attr) if tag=="q" else getattr(z,attr).index_select(0,idx)).cpu().reshape(
                -1,128 if attr=="codes" else 1) for tag,z in zip("qkv",(t,k,v))for attr in ("codes","scales")]
    native=result(q)
    old=result(quantize_prefill_qkv(*inputs,slots,k,v,rows=32,warps=8,head_major_v=True))
    new=result(quantize_post(*inputs,slots,k,v,rows=32,warps=8,head_major_v=True))
    data={}
    for i,tag in enumerate("qkv"):
        x=post[tag].float().view(-1,128)
        peak=x.abs().amax(1,keepdim=True)
        scale=torch.where(peak>0,peak*(1./127.),1.)
        div=x/scale
        gold=div.round().clamp(-127,127).to(torch.int8)
        a,b,c=(z[2*i] for z in (native,old,new))
        assert int((a!=b).sum())==case["input_delta"][tag]["changed"]
        assert torch.equal(old[2*i+1],scale) and torch.equal(new[2*i+1],scale)
        miss=b!=gold
        data[tag]=dict(n=x.numel(),legacy=int(miss.sum()),legacy_tie=int(((div-div.floor()==.5)&miss).sum()),
                     native=int((a!=gold).sum()),native_scale=int((native[2*i+1]!=scale).sum()),
                     refined=int((c!=gold).sum()),refined_vs_native=int((a!=c).sum()))
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--folder",type=Path)
    args=p.parse_args()
    assert __debug__ and not args.out.exists()
    torch.set_num_threads(5)
    z=probe()
    print(z,flush=True)
    save(args.out,z)
    if args.folder:
        z["cases"]={}
        for row in json.loads((args.folder/"capture.json").read_bytes())["cases"]:
            z["cases"][row["key"]]=real(row,args.folder)
            print(row["key"],z["cases"][row["key"]],flush=True)
        save(args.out,z)
