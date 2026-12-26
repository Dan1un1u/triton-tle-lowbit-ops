"""Measure the LUT datatype and range independently of QK and PV."""
import json
from pathlib import Path
import struct

import torch
import vllm_xpu._C
from launch_sdnn import SdnnKernel


def bits(x, typ):
    word = struct.pack("<e", x)
    return struct.unpack("<i", [struct.pack("<f",x),word+b"\0\0",word*2][typ])[0]


def measure():
    src = torch.linspace(-14.,9.,640).half()[:,None].expand(-1,64).contiguous()
    ks = torch.ones_like(src)
    qs = torch.ones(64,dtype=torch.half)
    op = SdnnKernel("ew_contract","ew_contract.xpubin")
    buf = [z.cuda() for z in (src,ks,qs)]
    out = torch.empty_like(src,device="cuda")
    stats = torch.empty(2,dtype=torch.long,device="cuda")
    rec = []
    for dtype, exponent, lower, flags in ((2,7,-72.,0),(1,5,-21.,2),(1,5,-21.,0),(1,7,-72.,0)):
        grid = lower+torch.arange(1024).float()/2**(10-exponent)
        values = grid.exp().clamp_max(65504).view(512,2).T.contiguous()
        arg = (values if dtype==2 else values.half()).cuda()
        ref = src.float() if flags & 2 else src.float().exp()
        for lid in ([559992] if dtype==2 or flags&2 else [559992 + (exponent-7)*16 + t for t in (16384,0)]):
            for code in ([0] if dtype==2 or flags&2 else [0,1,2]):
                lo=bits(grid[0],code)
                hi=bits(grid[-1],code)
                out.fill_(float("nan"))
                op(*buf,arg,out,stats,dtype,lid,lo,hi,exponent,64,flags,clusters=1,cores=8)
                x = out.cpu().float()
                cyc,peak = stats.cpu().tolist()
                err = float((x-ref).norm()/ref.norm())
                row = dict(dtype=dtype,flags=flags,exp=exponent,id=lid,fmt=code,clocks=cyc/64,
                           peak=hex(peak),err=err if err < 1.e10 else None,
                           sample=[str(round(float(v),9)) for v in x[[0,128,256,380,389,512,-1],0]])
                rec.append(row)
                print(dtype, flags, exponent, lid, code, round(cyc/64), row["peak"], round(err,6), row["sample"])
    Path("ew_contract.json").write_text(json.dumps(rec,indent=2))


if __name__=="__main__":
    measure()
