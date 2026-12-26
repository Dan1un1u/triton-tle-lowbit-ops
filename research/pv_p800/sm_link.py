import torch, vllm_xpu._C
from launch_sdnn import SdnnKernel
import json
from pathlib import Path
op=SdnnKernel("sm_link","sm_link.xpubin")
ticks=torch.zeros((192,8),dtype=torch.long,device="cuda")
invalid=torch.full((192,8),-1,dtype=torch.int,device="cuda")
results=[]
for n in [128,512,1024]*3:
    op(invalid,ticks,n,clusters=192,cores=8)
    host=invalid.cpu()
    assert host.eq(0).all(),host[:8]
    results.append(dict(steps=n,roles=[5,0,4],median_cycles=(ticks.cpu()[:,[5,0,4]].double().median(0).values/n).tolist(),invalid=int(host.sum())))
    print(results[-1])
Path("sm_link.json").write_text(json.dumps(results))
