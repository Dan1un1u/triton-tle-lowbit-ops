"""Offline M124 reproducer for the DTK/HCU compiler used for M106.

Compile four mathematically identical address expressions. No torch,
weights, GPU allocation or benchmark is needed. Optional real artifacts
are accepted only when their HSACO matches the recorded four-site run.
"""
import argparse
from collections import Counter
import hashlib
from importlib.metadata import version, PackageNotFoundError
import inspect
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace

import triton
import triton.language as tl
from triton._C.libtriton import ir, passes
from triton.backends.hcu.compiler import HIPBackend
from triton.backends.compiler import GPUTarget


@triton.jit
def _case(X,W,Y,FIX:tl.constexpr):
    m=tl.arange(0,128)
    n=tl.arange(0,256)
    k=tl.arange(0,64)
    x=X+2048*m[:,None]+k[None,:]
    w=W+128*n[None,:]+k[:,None]
    a=tl.zeros((128,256),tl.int32)
    for p in range(0,2048,64):
        if FIX==2:
            offset=p+(p>>7)*(255*128)
        elif FIX==3:
            offset=(p//128)*(256*128)+(p&127)
        else:
            offset=(p//128)*(256*128)+p%128
        if FIX==1:
            offset=tl.multiple_of(offset,64)
        a=tl.dot(tl.load(x+p),tl.load(w+offset),a,out_dtype=tl.int32)
    tl.store(Y+256*m[:,None]+n[None,:],a)


TARGET=GPUTarget("hip","gfx936",64)
NAMES=("full128","full128_hint","full128_add","full128_mask")


def verify():
    for width in (1,256):
        seen=[]
        for p in range(0,2048,64):
            base=(p//128)*(width*128)+p%128
            add=p+(p>>7)*((width-1)*128)
            mask=(p//128)*(width*128)+(p&127)
            assert base==add==mask and base%64==0
            for n in range(width):
                seen.append((base+n*128)//64)
        assert sorted(seen)==list(range(32*width))


def coalesce(source):
    ctx=ir.context()
    ir.load_dialects(ctx)
    HIPBackend(TARGET).load_dialects(ctx)
    mod=ir.parse_mlir_module(str(source),ctx)
    mod.context=ctx
    pm=ir.pass_manager(ctx)
    passes.ttir.add_convert_to_ttgpuir(pm,"hip:gfx936",8,64,1)
    pm.run(mod,"make_ttgir_early")
    early=layout(str(mod))
    pm=ir.pass_manager(ctx)
    passes.ttgpuir.add_coalesce(pm)
    pm.run(mod,"coalesce_only")
    return early,layout(str(mod))


def layout(g):
    defs=dict(re.findall(r"^(#blocked\d*) = #ttg.blocked<\{(.*?)\}>",g,re.M))
    use=re.findall(r"(?:tt\.load |(?:hcug|amdg)\.buffer_load )[^\n]*?tensor<64x256x[^,]+, (#blocked\d*)>",g)
    assert use
    return sorted({defs[k] for k in use})


def counters(asm,ttgir,llir):
    return dict(layout=layout(ttgir),
        llvm_buffer_load=dict(Counter(re.findall(r"call [^\n]*?buffer\.load\.([^(]+)",llir))),
        instructions={n:asm.count(n) for n in ("buffer_load_ubyte","buffer_load_dwordx4",
                      "v_mmac_i32_16x16x32_i8")})


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def minimal(i):
    attrs={(j,):[["tt.divisibility",16],["tt.pointer_range",32]] for j in range(3)}
    src=triton.compiler.ASTSource(_case,signature=dict(X="*i8",W="*i8",Y="*i32",FIX="constexpr"),
                                  constexprs=dict(FIX=i),attrs=attrs)
    # In compiler-only containers the stub supplies only the requested
    # target. The generated kernel is never invoked by this program.
    triton.runtime.driver.set_active(SimpleNamespace(get_current_target=lambda:TARGET))
    k=triton.compile(src,target=TARGET,options=dict(num_warps=8,num_stages=2,enable_fp_fusion=False))
    a=k.asm
    summary=counters(a["amdgcn"],a["ttgir"],a["llir"])
    with tempfile.TemporaryDirectory() as d:
        src=Path(d)/"case.ttir"
        src.write_text(a["ttir"])
        before,after=coalesce(src)
    assert after==summary["layout"],(after,summary["layout"])
    summary.update(binary=sha(a["hsaco"]),lds=k.metadata.shared,input=before,after_coalesce=after)
    return summary


def production(cache,summary):
    raw=json.loads(summary.read_bytes())
    files={sha(f.read_bytes()):f for f in cache.rglob("_columns.hsaco")}
    result={}
    for n in NAMES:
        node=raw["binaries"][n]
        f=files[node["sha256"]]
        cfg=json.loads(f.with_suffix(".json").read_bytes())
        assert cfg["target"]==dict(backend="hip",arch="gfx936",warp_size=64)
        assert cfg["num_warps"]==8 and cfg["num_stages"]==2 and cfg["num_ctas"]==1
        early,first=coalesce(f.with_suffix(".ttir"))
        vals=[f.with_suffix("."+suffix).read_text() for suffix in ("amdgcn","ttgir","llir")]
        entry=counters(*vals)
        assert first==entry["layout"]
        counts=raw["resources"][n]["static"]
        for op,count in entry["instructions"].items():
            assert count==counts.get(op,0),(n,op,count,counts.get(op,0))
        entry.update(input=early,after_coalesce=first,vgprs=node["vgprs"],spills=node["spills"],
                     binary=node["sha256"],gate_us=raw["timing"]["gate"]["entries"][n]["mean_of_medians_us"])
        result[n]=entry
    return dict(commit=raw["study"],source=raw["sha256"],runs=result)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--cache",type=Path)
    cli.add_argument("--summary",type=Path)
    a=cli.parse_args()
    assert __debug__ and bool(a.cache)==bool(a.summary)
    verify()
    from triton.compiler.compiler import make_backend
    selected=make_backend(TARGET)
    assert type(selected) is HIPBackend, type(selected)
    out=dict(compiler=version("triton"),backend=sha(Path(inspect.getfile(HIPBackend)).read_bytes()),
             arch=TARGET.arch,plugin=type(selected).__module__,pass_name="ttgpuir.add_coalesce",tile=[128,256,64],
             offsets_equal=True,minimal={n:minimal(i) for i,n in enumerate(NAMES)})
    try: out["flagtree"]=version("flagtree")
    except PackageNotFoundError: out["flagtree"]=None
    if a.cache: out["production"]=production(a.cache,a.summary)
    print(json.dumps(out,allow_nan=False))
