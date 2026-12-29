"""Check all wave lanes, including four independent red zones per workgroup."""
from pathlib import Path
import ctypes as ct
import json
import torch
from ffn_native import library


def study(report):
    lib,code=library("ffn_stripe")
    fn=lib.ffn_stripe
    fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
    fn.restype=ct.c_int
    raw=torch.arange(2048*128,dtype=torch.int32).reshape(128,4,512)
    lanes=torch.arange(64)
    x=raw.cuda()
    y=torch.empty_like(x)
    found={}
    for n in [1,2,4]:
        for selector in (2,3,0,1):
            k=n+10*selector
            shuffle=selector%2
            def call():
                y.zero_()
                rc=fn(torch.cuda.current_stream().cuda_stream,k,x.data_ptr(),y.data_ptr())
                if rc: raise RuntimeError(("copy",k,rc))
            call()
            z=y.cpu()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph): call()
            for _ in range(35): graph.replay()
            assert torch.equal(z,y.cpu())
            assert torch.all(z[:,:,:128]==-1) and torch.all(z[:,:,128+64*n:]==-1)
            data=z[:,:,128:128+64*n]
            order=lanes^((lanes>>3)&3) if shuffle else lanes
            src=raw.flip(1)[:,:,64:64+n*64].reshape(128,4,64,n)[:,:,order]
            tests={"lane":src,"word":src.transpose(-2,-1)}
            for group in (4,8,16,32):
                tests["groups"+str(group)]=src.reshape(128,4,-1,group,n).transpose(-2,-1)
            matches=[name for name,ref in tests.items() if torch.equal(data,ref.reshape_as(data))]
            found[k]=dict(maps=matches,redzones=True,graph=True,dwords=data.numel(),
                          sample=data[0,0,:20].tolist())
            print("M52",k,matches,found[k]["sample"],flush=True)
    report.update(diagnostic=True,verified=all(f["maps"] for f in found.values()),maps=found)
    report["libraries"]["ffn_stripe"]=code
    Path("ffn-stripe.json").write_text(json.dumps(report,allow_nan=False)+"\n")
