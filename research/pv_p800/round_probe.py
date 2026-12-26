"""Characterize the placement of the rounding in mixed vs half EW."""
from pathlib import Path
import math
import torch
from ew_contract import bits
from launch_sdnn import SdnnKernel


def run():
    torch.set_num_threads(4)
    torch.manual_seed(7)
    op = SdnnKernel("ew_contract","ew_contract.xpubin")
    a=torch.randn(640,64).mul_(.002).half()
    ks=(torch.rand(640,1)*.15+.1).expand(-1,64).contiguous().half()
    qs=(torch.rand(64)*3000+6000).half()
    f=a.float()*ks.float()*qs.float()
    out=torch.empty_like(a,device="cuda")
    stats=torch.empty(2,device="cuda",dtype=torch.int64)
    lo=-20.8125
    grid=lo+torch.arange(1024)/32
    lut=grid.exp().clamp_max(65504.).half()
    table=lut.view(512,2).T.contiguous().cuda()
    abc=[x.cuda() for x in (a,ks,qs)]
    op(*abc,table,out,stats,1,576344,0,0,5,1,2,clusters=1,cores=8)
    c=out.cpu().float()
    variants=[f.half(), (a*ks)*qs,(ks*qs)*a,(a*qs)*ks]
    print("MUL_ULPS",[(int((x!=c).sum()),float((x-c).norm()/c.norm())) for x in variants])
    for anchor in (0.,4.2,12.,23.,-1.):
        u=float(torch.tensor(lo+anchor).half())
        op(*abc,table,out,stats,1,576344,bits(u,1),bits(11.15625+anchor,1),5,1,0,clusters=1,cores=8)
        actual=out.cpu().float()
        levels=[]
        for x in (c,f):
            for z in ((x-u),(x-u).half().float()):
                for blend in (0,1,2):
                    index=z.mul(32.).clamp(0.,1023.)
                    low=index.long()
                    fraction=index-low
                    l=lut[low].float()
                    h=lut[(low+1).clamp(max=1023)].float()
                    if blend==0: interp=(l+(h-l)*fraction).half()
                    if blend==1: interp=(l*(1.-fraction)).half()+(h*fraction).half()
                    if blend==2: interp=(z+lo).exp().clamp_max(65504.).half()
                    levels.append((round(float((interp-actual).norm()/actual.norm()),7),int((actual!=interp).sum())))
        print("EW_TABLE",anchor,levels)
    print("ROUNDING_PASS")


if __name__=="__main__":
    run()
