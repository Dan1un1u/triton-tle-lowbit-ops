"""Exercise DSOs with full-size inputs, red zones and alternating capture/launch."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import torch
from graph import read, capture_graph, digest
from runtime import Workspace
from trial import diff, check_build


def guarded_tensor(x,guards):
    n = x.numel()
    storage=torch.full((n+8192,),33,dtype=x.dtype,device=x.device)
    guards.extend((storage[:4096],storage[4096+n:]))
    return storage[4096:4096+n].view(x.shape)


def one(directory, tail, layer, ctx, count):
    data=read(ctx,layer)
    assert check_build(directory) and check_build(tail)
    candidate=Workspace(data,directory/"candidate.so",tail/"candidate.so",directory.name)
    check_path=directory.parent/directory.name.replace("-vendor-","-")
    check_build(check_path)
    explicit=Workspace(data,check_path/"candidate.so",tail/"candidate.so",check_path.name)
    out=torch.empty_like(data[0].codes,dtype=torch.bfloat16)
    explicit.run(out)
    expected=out.clone()
    assert torch.isfinite(out).all()
    guards=[]
    for field in ("key","value","hist","linear","scales","lse","state"):
        old=getattr(candidate,field)
        new=guarded_tensor(old,guards)
        if field=="linear":
            new.copy_(old)
        setattr(candidate,field,new)
    candidate.meta=candidate.scales[ctx//64*256:]
    out=guarded_tensor(out,guards)
    def run():
        return candidate.run(out)
    run()
    assert torch.equal(out,expected)
    g,_=capture_graph(torch.musa,run)
    for i in range(count):
        if i%8==0:
            out.fill_(float("nan"))
            candidate.state.fill_(float("nan"))
            candidate.hist.fill_((i%191)-95)
            candidate.meta.fill_(float("nan"))
        if i%2:
            g.replay()
        else:
            run()
        if i%8==0 or i%32==7 or i==count-1:
            assert torch.equal(out,expected),(i,diff(out,expected))
        if i%128==0 or i==count-1:
            assert torch.all(torch.cat([z.view(torch.uint8) for z in guards if z.dtype==torch.int8]).ne(0))
            assert bool(torch.stack([(z==33).all() for z in guards]).all())
            print(layer,ctx,i,"ok",flush=True)
    return dict(layer=layer,context=ctx,count=count,guards=len(guards),paired_equal=True,
                hash=hashlib.sha256(expected.cpu().view(torch.uint8).numpy()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("tail",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--count",type=int,default=512)
    a=p.parse_args()
    rows=[]
    for layer,ctx in ((23,16384),(23,24576),(23,32768),(0,32768),(47,32768)):
        rows.append(one(a.directory,a.tail,layer,ctx,a.count))
    a.output.write_text(json.dumps(dict(gpu=os.environ["PV_GPU"],variant=a.directory.name,
         sha256=[digest(x/"candidate.so") for x in (a.directory,a.tail)],results=rows),indent=2))
