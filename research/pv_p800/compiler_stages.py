"""Compile only. Trace the same pure copy as store_isolate, in an isolated lab.

Keep compiler output private. Digest the program and inspect the lowering of
the value-to-destination map at each stage. No kernel launch, device access
or modification of the installation is required.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("path",type=Path)
ap.add_argument("--row",action="store_true")
ap.add_argument("--sdnn",action="store_true")
ap.add_argument("--program",choices=("pure","indices","halfplanes","regroup"),default="pure")
args=ap.parse_args()
base=args.path
base.mkdir(exist_ok=False)
os.environ.update(TRITON_ALWAYS_COMPILE="1",TRITON_STORE_BINARY_ONLY="0",
    TRITON_CACHE_DIR=str(base.absolute()/"cache"),MLIR_ENABLE_DUMP="1")
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler.compiler import ASTSource,make_backend
from store_isolate import pure
from compiler_relayout import indices,halfplanes,regroup

target=GPUTarget("xpu",3,1)
backend=type(make_backend(target))
assert backend.__name__=="XPUBackend"
stages={}
adjoin=backend.add_stages


def save(key,mod):
    if hasattr(mod,"walk"):
        ops=[]
        def visit(op):
            ops.append(str(op.get_name()))
        mod.walk(visit)
        (base/(key+".ops.json")).write_text(json.dumps(ops))
    if key=="llir" and hasattr(mod,"_ir_for_lowering"):
        text=mod._ir_for_lowering()
        if not isinstance(text,bytes):
            text=text.encode()
    elif isinstance(mod,bytes):
        text=mod
    elif hasattr(mod,"_ir_asm"):
        text=mod._ir_asm()
        if not isinstance(text,bytes):
            text=text.encode()
    else:
        text=str(mod).encode()
        if not text and callable(getattr(mod,"str",None)):
            text=mod.str().encode()
        if not text and callable(getattr(mod,"str_nodebug",None)):
            text=mod.str_nodebug().encode()
    if not text:
        # Some deployments keep stringified MLIR empty. Only record
        # operation names available through the public walk interface.
        assert (base/(key+".ops.json")).is_file()
        return
    (base/key).write_bytes(text)
    stages[key]=dict(size=len(text),sha=sha256(text).hexdigest())


def wrap(self,pipeline,options,language=None):
    adjoin(self,pipeline,options,language)
    for key,func in pipeline.copy().items():
        def run(mod,metadata,inner=func,label=key):
            if label=="ttir":
                save("initial.mlir",mod)
            out=inner(mod,metadata)
            save(label,out)
            return out
        pipeline[key]=run


backend.add_stages=wrap
program=globals()[args.program]
signature={"A":"*fp32","C":"*fp32"}
constants={}
if args.program=="pure":
    signature["ROW"]="constexpr"
    constants["ROW"]=args.row
elif args.program=="indices":
    signature={"C":"*i32","COUNT":"constexpr"}
    constants["COUNT"]=64
attributes={(i,):[["tt.divisibility",16]] for i,dtype in enumerate(signature.values()) if dtype.startswith("*")}
source=ASTSource(fn=program,signature=signature,constexprs=constants,attrs=attributes)
try:
    mod=triton.compile(source,target=target,options=dict(is_sdnn=args.sdnn,enable_fp_fusion=False))
finally:
    backend.add_stages=adjoin
assert mod.metadata.is_sdnn==args.sdnn
doc=dict(source=sha256(program.src.encode()).hexdigest(),stages=stages,sdnn=args.sdnn,row=args.row,
         cores=int(mod.metadata.core_num))
(base/"record.json").write_text(json.dumps(doc,allow_nan=False))
print("TRACED",list(stages))
