"""Trace a logical banked store across FlagTree XPU lowering on P800.

All addresses describe 64 x 128 FP32 results, physically [2,128,32] except
the row-major control. Compare a saved reference and a live INT8 dot under
the same store. This is a correctness probe, never a performance numerator.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import torch
import vllm_xpu._C  # noqa
import triton
import triton.language as tl
from compare import emitted
from probe_tile import panels


@triton.jit
def banked(A,B,S,O,DOT:tl.constexpr,FORM:tl.constexpr):
    pid=tl.program_id(0)
    r=tl.arange(0,64)
    c=tl.arange(0,128)
    base=pid*8192
    dst=O+base
    if DOT:
        x=tl.load(A+base+r[:,None]*128+c[None,:])
        y=tl.load(B+pid*16384+c[:,None]*128+c[None,:])
        acc=tl.dot(x,tl.trans(y),out_dtype=tl.int32)
        z=acc.to(tl.float32)*160000.
    else:
        z=tl.load(S+base+r[:,None]*128+c[None,:])
    if FORM==0:
        tl.store(dst+r[:,None]*128+c[None,:],z)
    elif FORM==1:
        tl.store(dst+((r//32)*4096+r%32)[:,None]+c[None,:]*32,z)
    elif FORM==2:
        tl.store(dst+((r>>5)*4096+(r&31))[:,None]+c[None,:]*32,z)
    elif FORM==3:
        rid=tl.where(r>=32,r+4064,r)
        tl.store(dst+rid[:,None]+c[None,:]*32,z)
    elif FORM==4:
        u,v=tl.split(tl.permute(tl.reshape(z,(2,32,128)),(1,2,0)))
        h=tl.arange(0,32)
        tl.store(dst+h[:,None]+c[None,:]*32,u)
        tl.store(dst+4096+h[:,None]+c[None,:]*32,v)
    elif FORM==5:
        tl.store(dst+r[:,None]+c[None,:]*64,z)
    else:
        tl.store(dst+(r+4064*(r//32))[:,None]+c[None,:]*32,z)


def probe(a,b,source,dot,kind,n):
    buf=torch.full((n*8192+2*8192,),float("nan"),dtype=torch.float32,device=a.device)
    dest=buf[8192:-8192]
    kwargs=dict(enable_fp_fusion=False)
    try:
        comp=banked.warmup(a,b,source,dest,dot,kind,grid=(n,),**kwargs)
    except Exception as e:
        return dict(compile_failure=type(e).__name__)
    codes=dict(comp.asm)
    if "elf" in codes:
        codes["s"]=emitted(codes["elf"])
    obj={}
    for name,v in codes.items():
        if isinstance(v,str):
            v=v.encode()
        if isinstance(v,bytes) and v:
            obj[name]=[len(v),sha256(v).hexdigest()]
    instructions=Counter(re.findall(rb"^\s*([a-z][.a-z0-9_]*)\s+",codes.get("s",b""),re.M))
    banked[(n,)](a,b,source,dest,dot,kind,**kwargs)
    buf=buf.cpu()
    assert torch.isnan(buf[:8192]).all() and torch.isnan(buf[-8192:]).all()
    expected=source.view(n,64,128)
    if kind!=0:
        expected=expected.reshape(n,-1,64 if kind==5 else 32,128).transpose(-1,-2)
    g=buf[8192:-8192].view(n,-1)
    finite=torch.isfinite(g)
    good=g.round()==expected.contiguous().view(n,-1).cpu()
    return dict(assembly=obj,sdnn=bool(comp.metadata.is_sdnn),cores=int(comp.metadata.core_num),
                ops={k.decode():v for k,v in instructions.items() if k in (
                    b"mm",b"mm_acc",b"dma_cfg",b"dma_run",b"shuffle_coa",b"xwait",b"xfence")},
                written=int(finite.sum()),equal=int(good.sum()),total=g.numel(),
                first_indices=torch.nonzero(finite[0]).flatten().tolist()[:10],
                guard_elements=16384)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dump",action="store_true")
    # Restrict execution to previously bounded address variants. A
    # separate select-based writer failed in the initial toolchain trial.
    p.add_argument("--forms",nargs="+",type=int,choices=(0,1,2),default=[0,1,2])
    args=p.parse_args()
    torch.set_num_threads(6)
    if args.dump:
        os.environ.update(MLIR_ENABLE_DUMP="1",TRITON_KERNEL_DUMP="1",
                          TRITON_DUMP_DIR="/probe/ir",TRITON_ALWAYS_COMPILE="1")
    parts=[panels(i)[0] for i in (144,191)]
    x,y=(torch.cat([part[t] for part in parts])[:,:128,:].contiguous() for t in (0,1))
    assert x.shape==(24,64,128) and y.shape==(24,128,128)
    source=(x.long()@y.long().transpose(1,2)).float()
    assert source.abs().max()<2**24
    tensors=[val.cuda() for val in (x,y,source)]
    out=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],cases={})
    for form in args.forms:
        for dot in (False,True):
            name=("dot" if dot else "load")+"_"+str(form)
            entry=probe(*tensors,dot,form,x.size(0))
            out['cases'][name]=entry
            print("STORE_AB",name,entry.get("written"),entry.get("equal"),entry.get("compile_failure"),flush=True)
            Path("chain.json").write_bytes((json.dumps(out,indent=2,allow_nan=False)+"\n").encode())
