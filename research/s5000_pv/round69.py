"""Isolate FP32 division without round-to-integer or another use of its operands.

Must start in a fresh process with --image to test the image separately.
The synthetic inputs span the finite BF16 mantissas needed for S5000 QKV.
A mismatch here identifies a numerical path, not an owner of a compiler bug.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

if "--image" in sys.argv:
    assert "triton" not in sys.modules
    sys.path[:]=[p for p in sys.path if not p.startswith("/flagtree")]
    os.environ["PYTHONPATH"]=os.pathsep.join(p for p in os.environ.get("PYTHONPATH","").split(os.pathsep)
                                            if not p.startswith("/flagtree"))
    os.environ["TRITON_CACHE_DIR"]="/work/round69-image-cache"

import torch
import torch_musa
import triton
import triton.language as tl


@triton.jit
def quotient_only(X,S,D,N:tl.constexpr):
    i=tl.program_id(0)*256+tl.arange(0,256)
    v=tl.load(X+i,i<N,0.)
    s=tl.load(S+i,i<N,1.)
    tl.store(D+i,tl.div_rn(v,s),i<N)


SOURCE=r"""
#include <musa_runtime.h>
template<int rule>
__global__ void calc(const float *v,const float *s,float *d,int n){
    int i=int(blockDim.x*blockIdx.x+threadIdx.x);
    if(i<n){
        if constexpr (rule==0) d[i]=v[i]/s[i];
        else d[i]=__fdiv_rn(v[i],s[i]);
    }
}
extern "C" void run(const float *v,const float *s,float *d,int n,int rn,musaStream_t stream){
    if(rn) calc<1><<<(n+255)/256,256,0,stream>>>(v,s,d,n);
    else calc<0><<<(n+255)/256,256,0,stream>>>(v,s,d,n);
}
"""


def run(image):
    torch.set_num_threads(4)
    assert image != str(triton.__file__).startswith("/flagtree"),triton.__file__
    t=torch.arange(128,256,dtype=torch.float32)/128
    m,x,k=torch.meshgrid(t,t,torch.arange(9,dtype=torch.float32),indexing="ij")
    x=x*torch.exp2(-k)
    ok=x<=m
    v=torch.cat([x[ok],-x[ok]])
    s=m[ok].repeat(2)*(1./127.)
    div=v/s
    code=div.round().clamp(-127,127).to(torch.int8)
    h=lambda a:hashlib.sha256(a.numpy().tobytes()).hexdigest()
    def check(z):
        z=z.cpu()
        assert z.dtype==torch.float32 and z.shape==div.shape and torch.isfinite(z).all()
        return dict(digest=h(z),div_difference=int((div!=z).sum()),
            codes_difference=int((z.round().clamp(-127,127).to(torch.int8)!=code).sum()),
            max_ulp=int((z.view(torch.int32)-div.view(torch.int32)).abs().max()))
    a,b=v.to("musa"),s.to("musa")
    z=dict(gpu=os.environ["PV_GPU"],n=len(v),image=image,triton=triton.__version__,
           file=str(triton.__file__),source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           values=h(v),scales=h(s),reference=h(div),results={})
    dst=torch.full_like(a,float("nan"))
    if hasattr(tl,"div_rn"):
        ker=quotient_only[(triton.cdiv(len(v),256),)](a,b,dst,len(v),num_warps=4)
        z["results"]["tl_div_rn"]=check(dst)
        z["ir"]={}
        for kind in ("ttir","ttgir","llir"):
            if kind in ker.asm:
                ir=str(ker.asm[kind])
                z["ir"][kind]={item:ir.count(item) for item in
                                ("precise_divf","fdiv ","fdiv float","fdiv <2 x float>","llvm.fma","arith.divf","llvm.musa.")}
    z["results"]["torch_musa"]=check(a/b)
    if not image:
        with TemporaryDirectory(dir="/work") as td:
            work=Path(td)
            (work/"exact.mu").write_text(SOURCE)
            cmd=[shutil.which("mcc") or "/usr/local/musa/bin/mcc","--offload-arch=mp_31",
                "-std=c++17","-O3","-shared","-fPIC","exact.mu","-o","exact.so","-lmusart"]
            subprocess.run(cmd,cwd=td,check=True)
            z["mcc"]=cmd
            fn=ctypes.CDLL(str(work/"exact.so")).run
            fn.restype=None
            fn.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2+[ctypes.c_void_p]
            for i,name in enumerate(("mcc_plain","mcc_rn")):
                dst.fill_(float("nan"))
                fn(a.data_ptr(),b.data_ptr(),dst.data_ptr(),len(v),i,torch.musa.current_stream().musa_stream)
                z["results"][name]=check(dst)
    return z


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--image",action="store_true")
    args=p.parse_args()
    assert __debug__ and not args.out.exists()
    result=run(args.image)
    print(result,flush=True)
    args.out.write_text(json.dumps(result,allow_nan=False))
