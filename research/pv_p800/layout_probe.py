"""Separate destination addressing from the matrix multiply on XPU3.

All variants have the same 64 x 128 FP32 input and write a bijection onto two
physical [128,32] planes. No MMA, quantization, softmax or feedback. The
row-major arm verifies the page and sentinels only.
"""
import json
import hashlib
import os
from pathlib import Path
import torch
import vllm_xpu._C  # noqa
import triton
import triton.language as tl
from compare import emitted


@triton.jit
def copy_planes(A, C, FORM:tl.constexpr):
    x=tl.program_id(0)
    d=tl.arange(0,128)
    a=A+x*8192
    b=C+x*8192
    if FORM<4:
        r=tl.arange(0,64)
        v=tl.load(a+r[:,None]*128+d[None,:])
        if FORM==0:
            tl.store(b+r[:,None]*128+d[None,:],v)
        elif FORM==1:
            tl.store(b+((r//32)*4096+r%32)[:,None]+d[None,:]*32,v)
        elif FORM==2:
            tl.store(b+((r>>5)*4096+(r&31))[:,None]+d[None,:]*32,v)
        else:
            r0=tl.where(r<32,r,r+4064)
            tl.store(b+r0[:,None]+d[None,:]*32,v)
    elif FORM<7:
        i=tl.arange(0,32)
        bank=tl.program_id(1)
        v=tl.load(a+bank*4096+i[:,None]*128+d[None,:])
        if FORM==4:
            tl.store(b+bank*4096+i[:,None]+d[None,:]*32,v)
        elif FORM==5:
            tl.store(b+bank*4096+d[:,None]*32+i[None,:],tl.trans(v))
        else:
            dst=tl.make_block_ptr(b+bank*4096,(128,32),(32,1),(0,0),(128,32),(1,0))
            tl.store(dst,tl.trans(v))
    elif FORM==7:
        i=tl.arange(0,32)
        for h in tl.static_range(2):
            v=tl.load(a+h*4096+i[:,None]*128+d[None,:])
            tl.store(b+h*4096+i[:,None]+d[None,:]*32,v)
    elif FORM==8:
        r=tl.arange(0,64)
        v=tl.load(a+r[:,None]*128+d[None,:])
        tl.store(b+(((r//32)*4096+r%32)[:,None]+d[None,:]*32),v,r[:,None]<64)
    else:
        j=tl.arange(0,8192)
        off=(j//4096)*4096+(j%32)*128+(j//32)%128
        tl.store(b+j,tl.load(a+off))


LABELS=("linear","bracket","bits","select","affine","transpose","block","static","masked","flat")


def main():
    n=24
    torch.set_num_threads(4)
    x=torch.arange(n*64*128,dtype=torch.float32).reshape(n,64,128)+1.
    src=x.cuda()
    expected=x.view(n,2,32,128).transpose(-1,-2).contiguous().view(n,-1)
    data=dict(board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
              n=n,items={})
    for i,name in enumerate(LABELS):
        grid=(n,2) if 4<=i<7 else (n,)
        target=torch.full((n,64*128),float("nan"),device=src.device,dtype=torch.float32)
        report=data["items"][name]=dict(grid=grid)
        try:
            comp=copy_planes.warmup(src,target,i,grid=grid,enable_fp_fusion=False)
        except Exception as e:
            report["compile_failure"]=type(e).__name__
            print("LAYOUT_COMPILE",name,type(e).__name__,flush=True)
            continue
        items=dict(comp.asm)
        if "elf" in items:
            items["s"]=emitted(items["elf"])
        report["ir"]={}
        for k,content in items.items():
            if isinstance(content,str):
                content=content.encode()
            if not content or not isinstance(content,bytes):
                continue
            Path(f"copy-{name}.{k}").write_bytes(content)
            report["ir"][k]=[len(content),hashlib.sha256(content).hexdigest()]
        copy_planes[grid](src,target,i,enable_fp_fusion=False)
        got=target.cpu()
        check=expected if i else x.view_as(expected)
        report.update(elements=got.numel(),written=int(torch.isfinite(got).sum()),
             exact=int((check==got).sum()),exact_blocks=int((check==got).all(1).sum()),
             first_indices=torch.nonzero(torch.isfinite(got[0])).flatten().tolist()[:8])
        print("LAYOUT_WRITE",name,report["written"],report["exact"],sorted(report["ir"]),flush=True)
        if i==0:
            assert torch.equal(check,got)
        Path("copy-report.json").write_bytes((json.dumps(data,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
