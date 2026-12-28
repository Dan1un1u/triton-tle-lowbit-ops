"""D258. Duplicate the exact hidden quantizer across QKV column blocks.

Only W, WS and activation patterns from the model are available in the
GEMV record. The residual and the gain are synthetic. A deployed kernel
also requires an actual vLLM graph shadow of these inputs.
"""
import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl
from bench_five import paired
from o_replay import fingerprint
from mv_replay import read
from portable.rmsnorm import rmsnorm_bf16
from backends.hygon_bw1000.decode_gemv import packed_decode_gemv


@triton.jit
def _hidden_linear(X,R,Gamma,W,WS,Out,Residual,Codes,Scale,
                   N:tl.constexpr, EARLY:tl.constexpr, WORDS:tl.constexpr):
    pid=tl.program_id(0)
    i=tl.arange(0,2048)
    col=pid*N + tl.arange(0,N)
    j=tl.arange(0,WORDS)
    weights=W.to(tl.pointer_type(tl.int32))+col[:,None]*512+j[None,:]
    val=tl.load(X+i).to(tl.float32)+tl.load(R+i).to(tl.float32)
    g=tl.load(Gamma+i).to(tl.float32)
    if EARLY:
        w0=tl.load(weights)
    inv=tl.rsqrt(tl.sum(val*val,0)*(1./2048)+1.e-6)
    y=(val*inv).to(tl.bfloat16).to(tl.float32)
    z=(y*g).to(tl.bfloat16).to(tl.float32)
    peak=tl.max(tl.abs(z),0)
    f=z*(127./tl.where(peak>0.,peak,1.))
    f=tl.maximum(-127.,tl.minimum(127.,f))
    code=(f+12582912.).to(tl.int32,bitcast=True)-0x4b400000
    scale=peak*(1./127.)
    # Only program zero produces the next residual and diagnostic arrays.
    if pid==0:
        tl.store(Residual+i,val.to(tl.bfloat16))
        if Codes is not None:
            tl.store(Codes+i,code.to(tl.int8))
            tl.store(Scale,scale)
    # Pack consecutive INT8s in little endian order, matching v_dot4_i32_i8.
    a,b=tl.split(tl.reshape(code,(1024,2)))
    pair=(a&255)|((b&255)<<8)
    lo,hi=tl.split(tl.reshape(pair,(512,2)))
    packed=lo|(hi<<16)
    if WORDS==256:
        x0,x1=tl.split(tl.trans(tl.reshape(packed,(2,256))))
    else:
        x0=packed
    if not EARLY:
        w0=tl.load(weights)
    acc=tl.inline_asm_elementwise("v_dot4_i32_i8 $0, $1, $2, $3",constraints="=v,v,v,v",
        args=[w0,x0[None,:],tl.full((N,WORDS),0,tl.int32)],dtype=tl.int32,is_pure=True,pack=1)
    if WORDS==256:
        w1=tl.load(weights+256)
        acc=tl.inline_asm_elementwise("v_dot4_i32_i8 $0, $1, $2, $3",constraints="=v,v,v,v",
            args=[w1,x1[None,:],acc],dtype=tl.int32,is_pure=True,pack=1)
    sv=tl.load(WS+col).to(tl.float32)
    tl.store(Out+col,tl.sum(acc,1).to(tl.float32)*scale*sv)


def run(case,mode,check=False,info=None,*,out_buffer=None,res_buffer=None):
    x,r,g,w,ws,config=case
    if mode is None:
        _,res,(c,s)=rmsnorm_bf16(x,g,1.e-6,residual=r,quantize=True)
        out=packed_decode_gemv(c,w,s,ws,output_dtype=torch.bfloat16,**config)
    else:
        n,early,words=mode
        res=torch.empty_like(x) if res_buffer is None else res_buffer
        out=torch.empty((1,5120),dtype=torch.bfloat16,device=x.device) if out_buffer is None else out_buffer
        c=torch.empty_like(x,dtype=torch.int8) if check else None
        s=torch.empty((1,),dtype=torch.float32,device=x.device) if check else None
        kernel=_hidden_linear[(5120//n,)](x,r,g,w,ws,out,res,c,s,n,early,words,
                                         num_warps=4,num_stages=1,enable_fp_fusion=False)
        if info is not None:
            info.update(fingerprint(kernel))
    return (out,res,c,s) if check else (out,res)


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--rounds",type=int,default=50)
    opts=a.parse_args()
    torch.manual_seed(258)
    root=Path("/cases")
    source=json.loads((root/"inputs.json").read_bytes())
    cases=[]
    for item in source["items"]:
        if item["tag"]!="qkv":
            continue
        inputs=read(item)
        w=inputs["w"]
        assert w.shape==(5120,2048)
        x=(inputs["x"].float()*inputs["xs"].item()).bfloat16()
        g=(1.0+torch.randn(2048,device="cuda")*.05).bfloat16()
        r=(torch.randn(1,2048,device="cuda")*.25).bfloat16()
        cases.append((x,r,g,w,inputs["ws"],item["config"]))
    assert len(cases)==len(source["layers"])==8
    methods={"base":None,"v16":(16,False,256),"early16":(16,True,256),
             "flat16":(16,True,512),"early8":(8,True,256)}
    isa={}
    check={}
    def invoke(k):
        return tuple(q for c in cases for q in run(c,methods[k]))
    ref=[run(c,None,True) for c in cases]
    for key,m in methods.items():
        delta=[0]*4
        isa[key]={}
        run(cases[0],m,info=isa[key])
        for case,prev in zip(cases,ref,strict=True):
            trial=run(case,m,True)
            for i,(x,y) in enumerate(zip(trial,prev,strict=True)):
                delta[i]+=int((x!=y).sum())
        check[key]=delta
        print(key,delta,flush=True)
    timing,outputs=paired({k:lambda k=k:invoke(k) for k in methods},rounds=opts.rounds,burst=6)
    stats={}
    for k,out in outputs.items():
        wrong=sum(int((x!=y).sum()) for x,y in zip(out,outputs["base"],strict=True))
        stats[k]=dict(checked=check[k],timed=wrong,us=timing["median_us"][k]/len(cases))
    print(stats,flush=True)
    report=dict(complete=True,residual_source="synthetic",layers=source["layers"],
                methods=methods,stats=stats,isa=isa,timing=timing)
    Path("norm-qkv.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
