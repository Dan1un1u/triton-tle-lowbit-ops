"""Same logical copy with the same tensor arguments, toggling is_sdnn only."""
from hashlib import sha256
from collections import Counter
import inspect
import os
import re
from pathlib import Path
import json
import torch
import vllm_xpu._C  # noqa
import triton
import triton.language as tl
from triton.compiler.compiler import ASTSource
from compare import emitted


@triton.jit
def pure(A,C,ROW:tl.constexpr):
    pid=tl.program_id(0)
    r=tl.arange(0,64)
    d=tl.arange(0,128)
    a=A+pid*8192
    b=C+pid*8192
    v=tl.load(a+r[:,None]*128+d[None,:])
    if ROW:
        tl.store(b+r[:,None]*128+d[None,:],v)
    else:
        tl.store(b+((r//32)*4096+r%32)[:,None]+d[None,:]*32,v)


@triton.jit
def unused(A,C,ROW:tl.constexpr,LIVE:tl.constexpr):
    pid=tl.program_id(0)
    r=tl.arange(0,64)
    d=tl.arange(0,128)
    a=A+pid*8192
    b=C+pid*8192
    v=tl.load(a+r[:,None]*128+d[None,:])
    if LIVE:
        v=tl.dot(tl.dot(v,tl.trans(v)),v)
    if ROW:
        tl.store(b+r[:,None]*128+d[None,:],v)
    else:
        tl.store(b+((r//32)*4096+r%32)[:,None]+d[None,:]*32,v)


def evaluate(source,expected,mode,row):
    n=source.size(0)
    fn=unused if mode=="disabled" else pure
    args=(row,False) if mode=="disabled" else (row,)
    opts={"enable_fp_fusion":False}
    if mode in ("on","off"):
        opts["is_sdnn"]=mode=="on"
    buf=torch.full(((n+2),8192),float("nan"),dtype=torch.float32,device=source.device)
    dst=buf[1:-1]
    try:
        comp=fn.warmup(source,dst,*args,grid=(n,),**opts)
    except Exception as e:
        return dict(compile_failure=type(e).__name__)
    listing=emitted(comp.asm["elf"])
    ins=Counter(re.findall(rb"^\s*([a-z][.a-z0-9_]*)\s+",listing,re.M))
    report=dict(sdnn=bool(comp.metadata.is_sdnn),cores=int(comp.metadata.core_num),
            source_hash=sha256(fn.src.encode()).hexdigest(),elf_hash=sha256(comp.asm["elf"]).hexdigest(),
            asm_hash=sha256(listing).hexdigest(),n_asm=len(listing),
            operations={k.decode():v for k,v in ins.items() if k in (
                     b"mm",b"mm_acc",b"dma_cfg",b"dma_run",b"shuffle_coa",b"xwait",b"xfence")})
    assert not ins[b"mm"] and not ins[b"mm_acc"]
    fn[(n,)](source,dst,*args,**opts)
    host=buf.cpu()
    assert torch.isnan(host[0]).all() and torch.isnan(host[-1]).all()
    actual=host[1:-1]
    return dict(**report,guard_elements=16384,written=int(torch.isfinite(actual).sum()),
                exact=int((actual==expected).sum()),elements=actual.numel(),
                first=torch.nonzero(torch.isfinite(actual[0])).flatten().tolist()[:8])


def main():
    n=24
    torch.set_num_threads(4)
    ref=torch.arange(1,n*8192+1,dtype=torch.float32).view(n,8192)
    data=ref.cuda()
    v=ref.view(n,2,32,128).transpose(2,3).reshape(n,-1)
    root=Path(triton.__file__).parent
    audit={f:sha256((root/f).read_bytes()).hexdigest()
          for f in ("compiler/compiler.py","backends/xpu/compiler.py")}
    report=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                versions=audit,source_selector="tl.dot" in inspect.getsource(ASTSource.parse_options),
                rows={})
    for row in (True,False):
        for mode in ("default","off","on","disabled"):
            label=mode+("_linear" if row else "_banks")
            item=evaluate(data,ref if row else v,mode,row)
            report["rows"][label]=item
            print("SELECTOR",label,item.get("sdnn"),item.get("written"),
                  item.get("exact"),item.get("compile_failure"),flush=True)
            Path("select.json").write_bytes((json.dumps(report,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
