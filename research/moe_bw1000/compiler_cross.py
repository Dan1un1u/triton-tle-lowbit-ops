"""Offline pass attribution. Two installed HCU Triton compilers, no GPU needed.

Rebuild from each measured TTIR, then exchange the textual LLVM IR before
ISA generation. Count an edge as experimentally timed only if the .text
also matches a previously measured kernel. No shared cache is modified.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parent))
from ffn_compiler_ab import code_hash

KEYS=("ttgir","llir","amdgcn")
BACKENDS=("flag","dtk")


def fingerprint(text):
    return sha256(text.encode()).hexdigest()


def inspect(text,blob):
    stats={i:int(j) for i,j in re.findall(r"; (\w+): (\d+)",text)
           if i in ("NumVgprs","NumSgprs","Occupancy","ScratchSize")}
    return dict(isa=fingerprint(text),code=code_hash(blob),stats=stats,
                static_ops={k:text.count(k) for k in
                    ("s_waitcnt","s_barrier","v_pk_fma_f32","v_mmac_i32_16x16x32_i8")})


def child(base,kind,step):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import make_backend
    import inspect as inspect_module
    target=GPUTarget("hip","gfx936",64)
    triton.runtime.driver.set_active(SimpleNamespace(get_current_target=lambda:target))
    b=make_backend(target)
    cfg=json.loads((base/"inputs.json").read_bytes())
    out={}
    assert sha256(Path(inspect_module.getfile(type(b))).read_bytes()).hexdigest()==cfg["compiler"][kind]
    for task,options in cfg["options"].items():
        opts=b.parse_options(options)
        assert all(v==getattr(opts,k) for k,v in options.items())
        if step=="base":
            path=base/(task+".ttir")
            k=triton.compile(str(path),target=target,options=options)
            r=inspect(k.asm["amdgcn"],k.asm["hsaco"])
            r["stages"]={name:fingerprint(k.asm[name]) for name in KEYS}
            r["ttir"]=sha256(path.read_bytes()).hexdigest()
            for key in ("ttgir","llir"):
                (base/(task+kind+"."+key)).write_text(k.asm[key])
            out[task]=r
        else:
            out[task]={}
            for early in BACKENDS:
                meta={}
                if step=="ttgir":
                    from triton.compiler.compiler import IRSource
                    from triton._C.libtriton import ir
                    ctx=ir.context()
                    path=base/(task+early+".ttgir")
                    if early!=kind:
                        old,new=("amdg.","hcug.") if early=="dtk" else ("hcug.","amdg.")
                        raw_ir=path.read_text()
                        allowed={old+x for x in ("buffer_load","buffer_store")}
                        found=set(re.findall(re.escape(old)+r"\w+",raw_ir))
                        assert found==allowed,found
                        path=base/(task+early+"-for-"+kind+".ttgir")
                        path.write_text(raw_ir.replace(old,new))
                    obj=IRSource(str(path),ctx,b)
                    obj.module.context=ctx
                    src=b.make_llir(obj.module,meta,opts)
                else:
                    src=(base/(task+early+".llir")).read_text()
                isa=b.make_amdgcn(src,meta,opts)
                raw=b.make_hsaco(isa,meta,opts)
                out[task][early]=inspect(isa,raw)
                out[task][early]["llvm"]=fingerprint(src)
    (base/(kind+step+".json")).write_text(json.dumps(out,allow_nan=False))


def experiment(cache,report,temp):
    measured=json.loads(report.read_bytes())["compilers"]
    options=measured["options"]
    tmp=Path(temp)
    src=dict(options=options,compiler={k:measured[k]["compiler"] for k in BACKENDS})
    (tmp/"inputs.json").write_text(json.dumps(src))
    for task in options:
        h=measured["flag"]["kernels"][task]["ttir"]
        assert h==measured["dtk"]["kernels"][task]["ttir"]
        paths=[x for x in cache.glob("*/*.ttir") if sha256(x.read_bytes()).hexdigest()==h]
        assert paths,task
        (tmp/(task+".ttir")).write_bytes(paths[0].read_bytes())
    data={"inputs":src}
    for step in ("base","cross","ttgir"):
        group=data[step]={}
        for k in BACKENDS:
            env=dict(os.environ,TRITON_CACHE_DIR=str(tmp/(k+step)),TRITON_HOME=str(tmp))
            exe=[sys.executable,"-B"]
            if k=="dtk":
                exe.append("-I")
                env.pop("PYTHONPATH",None)
            subprocess.run(exe+[str(Path(__file__).resolve()),"--child",str(tmp),k,step],
                           env=env,check=True,timeout=180)
            group[k]=json.loads((tmp/(k+step+".json")).read_bytes())
            for task in options:
                got=group[k][task] if step=="base" else group[k][task][k]
                got["same_text"]=got["code"]==measured[k]["kernels"][task]["code"]
                if step!="ttgir": assert got["same_text"],(step,task,k)
    for step in ("cross","ttgir"):
        for late,prod in data[step].items():
            for task,rows in prod.items():
                for early,r in rows.items():
                    r["matches"]=[t for t in BACKENDS if r["code"]==data["base"][t][task]["code"]]
    # A second view with comments and source location attachment positions
    # removed. Never use it to claim two different executable objects match.
    from collections import Counter
    for task in options:
        def canonical(k):
            return (tmp/(task+k+".ttgir")).read_text().replace("hcug.","amdg.")
        def ops(k):
            return Counter(re.findall(r"\b(?:ttg?|amdg|arith|scf|math)\.[\w.]+",canonical(k)))
        a,c=map(ops,BACKENDS)
        data.setdefault("ttgir_difference",{})[task]=dict(flag=dict(a-c),dtk=dict(c-a),
            dialect_aliases=["buffer_load","buffer_store"],
            identical_after_aliases=canonical("flag")==canonical("dtk"))
    return data


if __name__=="__main__":
    if not __debug__: raise RuntimeError("assertions required")
    if sys.argv[1]=="--child":
        child(Path(sys.argv[2]),*sys.argv[3:])
    else:
        p=argparse.ArgumentParser()
        p.add_argument("cache",type=Path)
        p.add_argument("report",type=Path)
        args=p.parse_args()
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(experiment(args.cache,args.report,tmp),allow_nan=False))
