"""Compare FlagTree dot, TLE/raw and XCC on identical HBM panels.

This diagnostic excludes the Softmax, the auxiliary mass column and P packing.
QK and PV request unscaled dot products in FP32. The FlagTree XPU3 dot path
uses units of 1/160000. Restore those units, then require exact integer recovery
by nearest rounding. Matched packed layout has two 32-query bands; 'linear'
is a row-major diagnostic. Never time partial / invalid writes.
"""
import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path
import torch
import vllm_xpu._C
import triton
import triton.language as tl
from triton.experimental import tle
import compare_payload
from probe_tile import panels
from launch_sdnn import SdnnKernel
from check_mixed_stripes_k512 import measure


@triton.jit
def shared_body(A,B,C,IS_QK:tl.constexpr):
    tle.raw.call(compare_payload.pv_compare_inner,
                 (A,B,C,tl.program_id(0),tl.full((),IS_QK,tl.int32)))


@triton.jit
def math_body(A,B,C,IS_QK:tl.constexpr, LINEAR:tl.constexpr=False, RESTORE:tl.constexpr=False, PERMUTE:tl.constexpr=False):
    pid=tl.program_id(0)
    cols:tl.constexpr=640 if IS_QK else 128
    r=tl.arange(0,64)
    d=tl.arange(0,128)
    if IS_QK:
        x=tl.load(A+pid*8192+r[:,None]*128+d[None,:])
        for t in range(5):
            j=t*128+d
            y=tl.load(B+pid*81920+j[:,None]*128+d[None,:])
            z=tl.dot(x,tl.trans(y),out_dtype=tl.int32)
            out=z.to(tl.float32)*(160000. if RESTORE else 1.)
            if PERMUTE:
                trans=tl.permute(tl.reshape(out,(2,32,128)),(0,2,1))
                block=tl.make_block_ptr(C+pid*64*cols,(2,cols,32),(cols*32,32,1),(0,t*128,0),(2,128,32),(2,1,0))
                tl.store(block,trans)
            elif LINEAR:
                tl.store(C+pid*64*cols+r[:,None]*cols+j[None,:],out)
            else:
                store=C+pid*64*cols+((r//32)*cols*32+r%32)[:,None]+j[None,:]*32
                tl.store(store,out)
    else:
        z=tl.full((64,128),0,tl.int32)
        for t in range(5):
            j=t*128+d
            x=tl.load(A+pid*40960+j[:,None]*64+r[None,:])
            y=tl.load(B+pid*81920+j[:,None]*128+d[None,:])
            z=tl.dot(tl.trans(x),y,z,out_dtype=tl.int32)
        out=z.to(tl.float32)*(160000. if RESTORE else 1.)
        if PERMUTE:
            trans=tl.permute(tl.reshape(out,(2,32,128)),(0,2,1))
            block=tl.make_block_ptr(C+pid*64*cols,(2,cols,32),(cols*32,32,1),(0,0,0),(2,128,32),(2,1,0))
            tl.store(block,trans)
        elif LINEAR:
            tl.store(C+pid*64*cols+r[:,None]*cols+d[None,:],out)
        else:
            store=C+pid*64*cols+((r//32)*cols*32+r%32)[:,None]+d[None,:]*32
            tl.store(store,out)


@triton.jit
def half_body(A,B,C,IS_QK:tl.constexpr):
    pid=tl.program_id(0)
    bank=tl.program_id(1)
    cols:tl.constexpr=640 if IS_QK else 128
    r=tl.arange(0,32)
    d=tl.arange(0,128)
    base=C+(pid*2+bank)*cols*32
    if IS_QK:
        x=tl.load(A+pid*8192+(bank*32+r[:,None])*128+d[None,:])
        for t in range(5):
            j=t*128+d
            y=tl.load(B+pid*81920+j[:,None]*128+d[None,:])
            z=tl.dot(y,tl.trans(x),out_dtype=tl.int32)
            tl.store(base+j[:,None]*32+r[None,:],z.to(tl.float32)*160000.)
    else:
        z=tl.full((128,32),0,tl.int32)
        for t in range(5):
            j=t*128+d
            x=tl.load(A+pid*40960+j[:,None]*64+bank*32+r[None,:])
            y=tl.load(B+pid*81920+j[:,None]*128+d[None,:])
            z=tl.dot(tl.trans(y),x,z,out_dtype=tl.int32)
        tl.store(base+d[:,None]*32+r[None,:],z.to(tl.float32)*160000.)


def emitted(blob):
    # Match actual ELF bytes; never use a filename or timestamp alone.
    for f in Path(os.environ["TRITON_CACHE_DIR"]).glob("*/*.elf"):
        if f.stat().st_size!=len(blob) or f.read_bytes()!=blob:
            continue
        asm=f.with_suffix(".asm")
        if asm.exists():
            return asm.read_bytes()
    return b""


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",nargs="+",choices=("native","raw","dot","linear","unscaled","permute","banks","native_linear"),default=["native","native_linear","dot","linear","banks","unscaled"])
    parser.add_argument("--kind",nargs="+",default=["pv","qk"])
    parser.add_argument("--compile-only",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4)
    op=SdnnKernel("pv_compare","pv_compare.xpubin")
    results=dict(native=hashlib.sha256(op.blob).hexdigest(),uuid=os.environ["P800_EXPECTED_UUID"])
    probes=[panels(i)[0] for i in (144,191)]
    n=192
    for kind in args.kind:
        qk=int(kind=="qk")
        x,y=(torch.cat([row[idx] for row in probes]).repeat(8,1,1).contiguous()
             for idx in ((0,1) if qk else (3,5)))
        y=y[:,:,:128].contiguous()
        xh,yh=x.float(),y.float()
        ref=xh@yh.transpose(1,2) if qk else xh.transpose(1,2)@yh
        width=ref.size(2)
        a,b=x.cuda(),y.cuda()
        rec=results[kind]=dict(inputs=[list(x.shape),list(y.shape)],report={})
        calls={}
        for name in args.arm:
            out=torch.full((n,2,width,32),float("nan"),device="cuda",dtype=torch.float32)
            kwargs={"enable_fp_fusion":False}
            impl={"raw":shared_body,"banks":half_body}.get(name,math_body)
            grid=(n,2) if name=="banks" else (n,)
            if name=="permute":
                kwargs["PERMUTE"]=True
            if name in {"linear","dot","permute"}:
                kwargs["RESTORE"]=True
            if name=="linear":
                kwargs["LINEAR"]=True
            if name=="raw":
                # TLE's external device call is opaque to auto-detection. A
                # Bigcore launch cannot execute CDNN intrinsics.
                kwargs.update(is_sdnn=True,core_num=8)
            def invoke(output=out,arm=name,opts=kwargs,kernel=impl,shape=grid):
                if arm.startswith("native"):
                    return op(a,b,output,qk|(2 if arm=="native_linear" else 0),clusters=n,cores=8)
                return kernel[shape](a,b,output,qk,**opts)
            print("COMPARE", kind,name,flush=True)
            try:
                report=rec["report"][name]={}
                if not name.startswith("native"):
                    comp=impl.warmup(a,b,out,qk,grid=grid,**kwargs)
                    md=comp.metadata
                    report["sdnn"]=bool(md.is_sdnn)
                    report["cores"]=int(md.core_num)
                    print("LAUNCH_POLICY",name,report["sdnn"],report["cores"])
                    if name=="raw" and not (md.is_sdnn and md.core_num==8):
                        raise ValueError("SDNN launch metadata required")
                    report["assembly"]={}
                    codes=dict(comp.asm)
                    if "elf" in codes:
                        assembly=emitted(codes["elf"])
                        codes["s"]=assembly
                        ops=Counter(re.findall(rb"^\s*([a-z][.a-z0-9_]*)\s+",assembly,re.M))
                        report["instructions"]={k.decode():v for k,v in ops.items()
                                                if k.startswith((b"mm",b"dma",b"ds_",b"shuffle",b"xfence",b"xwait",b"xsignal",b"st"))}
                    for label,code in codes.items():
                        if isinstance(code,str):
                            code=code.encode()
                        if not isinstance(code,bytes) or not code:
                            continue
                        Path(f"cmp-{kind}-{name}.{label}").write_bytes(code)
                        report["assembly"][label]=[len(code),hashlib.sha256(code).hexdigest()]
                if args.compile_only or name=="raw":
                    continue
                invoke()
                actual=out.cpu()
                if name not in {"native_linear","linear"}:
                    actual=actual.transpose(2,3)
                actual=actual.reshape_as(ref)
                report.update(finite=int(torch.isfinite(actual).sum()),n=actual.numel(),
                              zeros=int((actual==0).sum()),maximum_difference=float((actual-ref).abs().nan_to_num().max()),
                              matching_panels=int((actual==ref).flatten(1).all(1).sum()))
                if not torch.equal(actual,ref):
                    print("MISMATCH",name,report["finite"],actual[0,0,:4].tolist(),ref[0,0,:4].tolist())
                mismatch=int((actual!=ref).sum())
                report["different"]=mismatch
                roundtrip=int((actual.round()!=ref).sum())
                report["roundtrip_mismatch"]=roundtrip
                report["relative_l2"]=float((actual-ref).norm()/ref.norm()) if report["finite"]==report["n"] else None
                if not roundtrip and name!="unscaled":
                    calls[name]=invoke
                print("VERIFY_COMPARE",kind,name,mismatch,flush=True)
            except Exception as exc:
                rec["report"][name]={"failure":type(exc).__name__}
                print("COMPILE_EXCEPTION",kind,name,repr(exc)[:1200])
        if calls:
            rec["timing"]=measure(calls)
            print("MEASURE_COMPARE",kind,{k:v["ms"] for k,v in rec["timing"].items()})
        Path("compare.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    main()
