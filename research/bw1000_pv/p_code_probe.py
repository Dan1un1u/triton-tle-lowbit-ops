"""Isolate the rounding and byte placement used by the hardware P encoders."""
import ctypes as ct
import json
from pathlib import Path

import torch


def run(native):
    fun=native.lib.bw_code
    fun.argtypes=[ct.c_ulonglong]*3+[ct.c_int,ct.c_void_p]
    fun.restype=ct.c_int
    out=dict(binary=native.digest,tests=[])
    def exercise(kind,x,s):
        x=x.contiguous().reshape(-1,4)
        s=s.expand(len(x)).contiguous()
        assert (x>=0).all() and (s>0).all()
        assert float((x*s[:,None]).max())<=127.001
        expected=(x.double()*s[:,None].double()).round().to(torch.uint8).view(-1)
        encoded=torch.empty((6,len(x)*4),device=x.device,dtype=torch.uint8)
        assert fun(x.data_ptr(),s.data_ptr(),encoded.data_ptr(),len(x),torch.cuda.current_stream().cuda_stream)==0
        faults=(encoded!=expected[None,:]).sum(1).tolist()
        err=(encoded.int()-expected[None,:].int()).abs().amax(1).tolist()
        assert faults[:3]==[0,0,0],(kind,faults)
        print("P code",kind,len(expected),faults,err,flush=True)
        out["tests"].append(dict(case=kind,count=len(expected),changed=faults,maximum=err))
    one=torch.ones(1,device="cuda",dtype=torch.float32)
    grid=torch.arange(127,device="cuda",dtype=torch.float32)+.5
    exercise("ties-even",grid.repeat(4),one)
    sides=torch.cat([torch.nextafter(grid,grid+step) for step in (-.25,.25)])
    exercise("both-sides",sides.repeat(2),one)
    g=torch.Generator(device="cuda").manual_seed(223)
    x=torch.rand((1<<20,4),device="cuda",generator=g)
    tags=(torch.rand((len(x),1),device="cuda",generator=g)*40-20).exp2()
    val=x*tags
    exercise("random",val,(127./tags).view(-1))
    Path("p-codes.json").write_text(json.dumps(out,indent=2)+"\n")
