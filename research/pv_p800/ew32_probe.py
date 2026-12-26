"""Recover the type-2 EW interpolation law with original production table bits."""
from pathlib import Path
import hashlib
import json
import math
import struct
import torch
from ew_contract import bits
from launch_sdnn import SdnnKernel


def run():
    torch.set_num_threads(3)
    op=SdnnKernel("ew_contract","ew_contract.xpubin")
    torch.manual_seed(3222)
    hw=Path("exp-table.dat").read_bytes()
    grid=torch.frombuffer(bytearray(hw),dtype=torch.float32).view(2,512).T.contiguous().flatten()
    assert grid[576]==1 and grid[568]<1
    table=grid.reshape(-1,2).T.contiguous().cuda()
    x=torch.randn(640,64).mul_(.002).clamp_(-.006,.006).half()
    k=(torch.rand(640,1)*.11+.07).expand(-1,64).contiguous().half()
    s=(torch.rand(64)*3000+6000).half()
    z=x.float()*s.float()*k.float()
    inputs=[v.cuda() for v in (x,k,s)]
    out=torch.empty_like(x,device="cuda")
    meta=torch.empty(2,device="cuda",dtype=torch.int64)
    data={}
    for offset in (0.,1.5625,3.94,7.27,11.861):
        low=torch.tensor(offset-72.).float()
        op(*inputs,table,out,meta,2,559992,bits(float(low),0),bits(offset+55.875,0),
           7,1,0,clusters=1,cores=8)
        actual=out.cpu().float()
        assert actual.isfinite().all()
        recorded=struct.unpack("<f",struct.pack("<I",int(meta.cpu()[1])))[0]
        idx=((z-low)*8.).clamp(0.,1023.)
        j=idx.long()
        r=idx-j
        a=grid[j]
        b=grid[(j+1).clamp_max(1023)]
        raw=(1.-r)*a+r*b
        variants=dict(analytic=(z-offset).exp(),linear=a+(b-a)*r,separate=raw,
                      two=torch.lerp(a,b,r),first_half=z.half().float().sub(offset).exp())
        rows={}
        for key,v in variants.items():
            t=v.half().float()
            rows[key]=dict(different=int((t!=actual).sum()),l2=float((actual-t).norm()/actual.norm()),
                           raw_peak=float(v.amax()),rounded_peak=float(t.amax()))
        print("EW32",offset,recorded,{k:v["different"] for k,v in rows.items()},
              float(actual.amax()),float(raw.max()),flush=True)
        data[offset]=dict(readout=recorded,device_max=float(actual.max()),cycles=int(meta[0]),
                          size=x.numel(),variants=rows)
    return dict(kernel=hashlib.sha256(op.blob).hexdigest(),table=hashlib.sha256(hw).hexdigest(),items=data)


if __name__=="__main__":
    Path("ew32.json").write_text(json.dumps(run(),allow_nan=False))
