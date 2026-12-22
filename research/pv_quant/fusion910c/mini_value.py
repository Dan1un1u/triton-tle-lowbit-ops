"""Full-page code equality, exact half-integer cases and graph timing for the V writer."""
from hashlib import sha256
from pathlib import Path
import json
from statistics import median
import sys
import torch
import torch_npu  # noqa: F401
import value_runtime as candidate
from c8_prefill_source import write_prefill
from replay_fallback import capture, graph_samples


@torch.inference_mode()
def run(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=False
    assert torch.npu.device_count()==1
    torch.set_num_threads(3)
    gen=torch.Generator().manual_seed(1879)
    device="npu:0"
    v=torch.empty(32768,2,128,dtype=torch.bfloat16,device=device)
    s=torch.ones(2,128,dtype=torch.bfloat16,device=device)
    kernels={n:candidate.load(n) for n in ("64_0","128_0","256_0","128_1","256_1")}
    names=["old",*kernels]
    pages={n:torch.full((65,2,4,512,32),-128,device=device,dtype=torch.int8) for n in names}

    def writer(n):
        if n=="old":
            write_prefill((v,v),(s,s),(pages[n],pages[n]),64,write_key=False)
        else:
            kernels[n](v,s,pages[n])

    v.zero_()
    for n in names:
        for _ in range(3):
            writer(n)
    torch.npu.synchronize()
    replays={n:capture(lambda n=n:writer(n)) for n in names}
    checks=[]
    for case in ("random","ratio","ties","random2"):
        if case=="ratio":
            # For each possible BF16 scale mantissa, reach both sides of every
            # relevant quotient exponent. Build on CPU to avoid device fast math.
            scale=(torch.arange(128).repeat(2)+128).reshape(2,128)/128.
            values=torch.tensor([i*2.**j/128 for i in range(128,256) for j in range(-4,10)])
            raw=torch.cat((values,-values)).view(-1,1,1).expand(-1,2,128)
            val=raw.repeat((10,1,1))[:32768]
        elif case=="ties":
            scale=torch.pow(2.,(torch.arange(256)%12-9).view(2,128))
            val=(torch.arange(32768).view(-1,1,1)%264-131.5)*scale
        else:
            scale=(torch.rand((2,128),generator=gen)+.05)*.008
            val=torch.randn((32768,2,128),generator=gen)*.43
        scale=scale.bfloat16().contiguous()
        val=val.bfloat16().contiguous()
        ref=(val.float()/scale.float()).round().clamp(-127,127).to(torch.int8)
        s.copy_(scale)
        v.copy_(val)
        bad={}
        for n,graph in replays.items():
            pages[n].fill_(-128)
            graph()
            actual=pages[n].cpu()
            assert bool((actual[64]==-128).all())
            codes=actual[:64].permute(0,3,1,2,4).contiguous().view_as(ref)
            bad[n]=int((codes!=ref).sum())
            if bad[n]:
                errors=(codes!=ref)
                print("example",case,n,bad[n],(codes[errors][:6],ref[errors][:6]),flush=True)
        print("V_CHECKS",case,bad,flush=True)
        checks.append(dict(case=case,bad=bad))
    times=graph_samples(replays,144)
    result=dict(completed=True,checks=checks,board=json.loads(Path(__file__).with_name(
        "sweep.json").read_bytes())["board"],ms=times,
        digest=sha256(Path(candidate.__file__).read_bytes()).hexdigest(),
        binary=sha256(candidate.BINARY.read_bytes()).hexdigest(),
        median_us={k:median(t)*1000 for k,t in times.items()})
    out.write_text(json.dumps(result,allow_nan=False))
    print(result["median_us"])


if __name__=="__main__":
    run(Path(sys.argv[1]))
