"""Writer replay for every possible position and twice-updated live slots."""
import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
import torch_npu  # noqa: F401
from c8_logical_pages import write_token
from replay_fallback import capture, graph_samples
import token_runtime


def run_one(dtype):
    gen=torch.Generator().manual_seed(990)
    shape=(2,2,128)
    x=torch.zeros(shape,dtype=torch.bfloat16,device="npu")
    scale=torch.ones_like(x)
    slot=torch.tensor([0],device="npu",dtype=dtype)
    sources=x.unbind()
    scales=scale.unbind()
    packed={n:torch.full((2,65,2,4,512,32),-128,dtype=torch.int8,device="npu")
            for n in ("old","new")}
    launch=token_runtime.load(dtype)

    def write(n):
        if n=="old":
            write_token(sources,scales,packed[n].unbind(),slot,32768,128)
        else:
            launch(sources,scales,packed[n].unbind(),slot)

    for n in packed:
        for _ in range(4):
            write(n)
    torch.npu.synchronize()
    steps={n:capture(lambda n=n:write(n)) for n in packed}
    gold=torch.full((2,512,2,128),-128,dtype=torch.int8)
    checks=[]
    for i in range(3):
        order=[-1,*torch.randperm(128,generator=gen).tolist(),-1]
        for j in order:
            if i==0:
                s=(torch.rand(shape,generator=gen)+.01)/36
                val=torch.randn(shape,generator=gen)
            elif i==1:
                s=torch.pow(2.,(torch.arange(512).view(shape)%12-8))
                val=((torch.arange(512).view(shape)+j)%264-131.5)*s
            else:
                s=(torch.arange(512).view(shape)%128+128)/128
                val=(j+128)*torch.pow(2.,torch.arange(512).view(shape)%21-15)
                val[0]*=-1
            if j==-1:
                val.fill_(9999.)
            s=s.bfloat16()
            val=val.bfloat16()
            scale.copy_(s)
            x.copy_(val)
            slot.fill_(-1 if j==-1 else (1+i*18+j*3)*128+j)
            if j>=0:
                gold[:,j]=(val.float()/s.float()).round().clamp(-127,127).to(torch.int8)
            for g in steps.values():
                g()
        check={}
        for name,store in packed.items():
            host=store.cpu()
            assert bool((host[:,:64]==-128).all())
            page=host[:,64].permute(0,3,1,2,4).reshape(2,512,2,128)
            check[name]=int((page!=gold).sum())
        print("TOKEN_CHECK",str(dtype),i,check,flush=True)
        checks.append(check)

    def replay(n):
        for j in range(48):
            write(n)

    slot.fill_(128+93)
    batch={n:capture(lambda n=n:replay(n)) for n in packed}
    timing=graph_samples(batch,160)
    return dict(checks=checks,ms=timing,median_us={n:median(v)*1000 for n,v in timing.items()})


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=False
    torch.set_num_threads(3)
    assert torch.npu.device_count()==1
    modes={str(t):run_one(t) for t in (torch.int64,torch.int32)}
    record=dict(completed=True,modes=modes,
                board=json.loads(Path(__file__).with_name("sweep.json").read_bytes())["board"],
                digest=sha256(Path(token_runtime.__file__).read_bytes()).hexdigest(),
                binary=sha256(token_runtime.BINARY.read_bytes()).hexdigest())
    out.write_text(json.dumps(record,allow_nan=False))
    print("TOKEN_TIMING",{k:m["median_us"] for k,m in modes.items()})


if __name__=="__main__":
    main(Path(sys.argv[1]))
