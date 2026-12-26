"""Check EW interleaved interpolation weights at exactly representable inputs."""
from pathlib import Path
import torch
from ew_contract import bits
from launch_sdnn import SdnnKernel


def run():
    torch.set_num_threads(4)
    op=SdnnKernel("ew_contract","ew_contract.xpubin")
    x=torch.arange(640*64).view(640,64).float()%4096/1024.0
    buf=[t.half().cuda() for t in (x,torch.ones_like(x),torch.ones(64))]
    o=torch.empty_like(buf[0])
    stats=torch.empty(2,dtype=torch.long,device="cuda")
    grid=torch.arange(1024).float()/32.
    tables=[
        torch.ones_like(grid),
        1.-(torch.arange(1024)%2),
        (torch.arange(1024)%2).float(),
        grid.exp().clamp_max(65504.),
    ]
    a=[]
    for t in tables:
        table=t.view(512,2).T.contiguous().half().cuda()
        op(*buf,table,o,stats,1,576344,bits(0.,1),bits(float(grid[-1]),1),5,1,0,clusters=1,cores=8)
        a.append(o.cpu().float())
    for j,t in enumerate(a):
        print("TBL",j,t.flatten()[:65:4].tolist())
    lo=(x*32).long()
    lut=tables[-1].half().float()
    fp=torch.where(lo%2==0,a[1],a[2])
    fq=torch.where(lo%2==0,a[2],a[1])
    p=lut[lo]*fp
    q=lut[lo+1]*fq
    print("DIFF",[(int((a[-1]!=v).sum()),float((a[-1]-v).norm()/a[-1].norm())) for v in (
        (p+q).half(),p.half()+q.half(),(p+q.half()).half(),(p.half()+q).half())])


if __name__=="__main__":
    run()
