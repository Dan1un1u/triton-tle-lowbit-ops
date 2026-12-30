"""M219. Offline gfx936 compile. No launch or model data required."""
import ast
import importlib.util
import json
from hashlib import sha256
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def body(f,names):
    s=f.read_text(encoding="utf8")
    lines=s.splitlines(keepends=True)
    funcs=[n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name in names]
    assert {f.name for f in funcs}==set(names)
    return "\n".join("".join(lines[n.lineno-2:n.end_lineno]) for n in funcs)+"\n"


def source(lab,port):
    return ("import triton\nimport triton.language as tl\n"
        + body(lab/"ffn_round.py",["_bf","_inv"])
        + body(port/"swiglu.py",["_swiglu_round_codes"])
        + body(lab/"ffn_peak_carry.py",["_product","_send","_quant","_load_scale","_finish","_retain"]))


def generate(tmp,name,src):
    mod="audit_carry_"+name
    path=tmp/(mod+".py")
    path.write_text(src,encoding="utf8")
    info=importlib.util.spec_from_file_location(mod,path)
    module=importlib.util.module_from_spec(info)
    sys.modules[mod]=module
    info.loader.exec_module(module)
    return module._retain


def compile_one(target,f,channel):
    from triton.compiler.compiler import ASTSource
    import triton
    from ffn_compiler_ab import code_hash
    sig=dict(X="*i8",W="*i8",S="*fp32",U="*fp32",O="*i64",P="*i32",
             H="*bf16",Y="*i8",Steps="*fp32",Peaks="*i32" if channel==3 else "*fp32",Done="*i32")
    const=dict(CHANNEL=channel,ORACLE=False,HOLD=True)
    assert set(f.arg_names)==set(sig)|set(const)
    src=ASTSource(fn=f,signature={n:sig.get(n,"constexpr") for n in f.arg_names},constexprs=const,
                  attrs={(i,):[["tt.divisibility",16]] for i,n in enumerate(f.arg_names) if n in sig})
    out=triton.compile(src,target=target,options=dict(num_warps=8,num_stages=2,enable_fp_fusion=False))
    asm=out.asm["amdgcn"]
    body=out.asm["ttgir"]
    iters=[s for s in body.splitlines() if "scf.for" in s]
    assert iters
    def val(name):
        return int(re.search("; "+name+r": (\d+)",asm)[1])
    counts={nm:asm.count(nm) for nm in ("scratch_store","scratch_load","s_barrier","v_mmac_i32_16x16x32_i8")}
    return dict(text=code_hash(out.asm["hsaco"]),lds=out.metadata.shared,
                vgpr=val("NumVgprs"),scratch=val("ScratchSize"),opcode=counts,
                static_loops=len(iters),bf16_loop_arguments=iters[0].count("128x128xbf16"))


def experiment(lab,port):
    import triton
    from triton.backends.compiler import GPUTarget
    target=GPUTarget("hip","gfx936",64)
    triton.runtime.driver.set_active(SimpleNamespace(get_current_target=lambda:target))
    s=source(lab,port)
    a="tl.range(i//6,639,stride"
    b=",num_stages=1,loop_unroll_factor=1"
    c=",disable_licm=True"
    needle=a+b+c+")"
    assert s.count(needle)==1
    rows={}
    with TemporaryDirectory() as tmp:
        for name,expr in (("plain","range(i//6,639,stride)"),("hint",a+b+")"),
                          ("licm",a+c+")"),("both",needle)):
            f=generate(Path(tmp),name,s.replace(needle,expr))
            for channel in (2,3):
                rows[name+str(channel)]=compile_one(target,f,channel)
    return dict(source_sha256=sha256(s.encode()).hexdigest(),triton=triton.__version__,
                target=str(target),aligned=16,compiler_only=True,hold=True,oracle=False,results=rows)


if __name__=="__main__":
    folder=Path(__file__).resolve().parent
    print(json.dumps(experiment(folder,Path(sys.argv[1])),allow_nan=False))
