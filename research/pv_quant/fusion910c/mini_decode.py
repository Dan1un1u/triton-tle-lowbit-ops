"""Compare graph output bits and all slots with C8 on identical decode data."""
from hashlib import sha256
from pathlib import Path
import json
from statistics import median
import sys
import torch
import torch_npu  # noqa: F401
import decode_producer as candidate
from decode_qk_rope_by_head_v3 import launch
from c8_logical_pages import write_token
from replay_fallback import capture, graph_samples


@torch.inference_mode()
def run(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format=False
    assert torch.npu.device_count()==1
    torch.set_num_threads(2)
    gen=torch.Generator().manual_seed(252)
    device="npu:0"
    def normal(*shape):
        return torch.randn(*shape,generator=gen).to(torch.bfloat16).to(device)
    x=normal(1,2560)
    w=[normal(128) for _ in range(2)]
    v=normal(33000,128)
    pos=torch.tensor([32768],device=device,dtype=torch.int64)
    slot=pos.clone()
    scale=tuple((normal(2,128).abs()+.5)/44 for _ in range(2))
    scale[0][0,5]=0
    names=["old","candidate"]
    def buffers():
        y=tuple(torch.empty((1,z),device=device,dtype=torch.bfloat16) for z in (2048,256,256))
        pages=tuple(torch.full((65,2,4,512,32),-128,device=device,dtype=torch.int8) for _ in (0,1))
        return y,pages
    pairs={n:buffers() for n in names}
    def call(n):
        y,pages=pairs[n]
        a=(x,*y,*w,pos,v)
        if n=="old":
            launch(*a)
            write_token(y[1:],scale,pages,slot,32768,128)
        else:
            candidate.launch(a,scale,pages,slot)
    for n in names:
        for _ in range(4):
            call(n)
    torch.npu.synchronize()

    def batch(n):
        for _ in range(48):
            call(n)
    captures={n:capture(lambda n=n:batch(n)) for n in names}
    checks=[]
    for i in [0,1,63,94,126,127,-1]:
        physical=98*128+i if i>=0 else -1
        pos.fill_(32768+max(i,0))
        slot.fill_(physical)
        x.copy_(normal(1,2560))
        if i==1:
            # Explicit positive and negative tie-to-even and saturation.
            scale[1].fill_(.5)
            x[0,-256:]=torch.tensor([0.,.25,.75,-.25,-.75,63.75,-71.,70.],dtype=x.dtype).repeat(32).to(device)
        for n,g in captures.items():
            for page in pairs[n][1]:
                page.fill_(-128)
            g()
        def result(n):
            a,b=pairs[n]
            return [t.cpu() for t in (*a,*b)]
        left,right=result("old"),result("candidate")
        diff=[int((a!=b).sum()) for a,b in zip(left,right)]
        if any(diff[3:]) and i>=0:
            for j in (0,1):
                a,b=[t[3+j][64,:,:,i,:].reshape(-1) for t in (left,right)]
                values=left[1+j].float().view(-1)
                scales=scale[j].cpu().float().view(-1)
                print("synthetic mismatch",i,j,
                      [(z,float(values[z]),float(scales[z]),int(a[z]),int(b[z]))
                       for z in torch.where(a!=b)[0][:10].tolist()])
        assert not any(diff),(i,diff)
        changes=[int((a!=-128).sum()) for a in left[3:]]
        assert changes==([256,256] if i>=0 else [0,0]),changes
        checks.append(dict(position=i,diff=diff,changed=changes))
    slot.fill_(98*128+125)
    times=graph_samples(captures,120)
    result=dict(completed=True,n=48,checks=checks,board=json.loads((Path(__file__).with_name("sweep.json")).read_bytes())["board"],
                digest=sha256(Path(candidate.__file__).read_bytes()).hexdigest(),ms=times,
                median_us={k:median(s)*1000 for k,s in times.items()})
    out.write_text(json.dumps(result,allow_nan=False))
    print(result["median_us"])


if __name__=="__main__":
    run(Path(sys.argv[1]))
