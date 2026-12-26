"""Ablate sorting and index construction separately from score prediction.

Require a graph that responds to changed scores; an operator materialized
on the host at capture time must fail the permutation audit.
"""
import hashlib
import json
import os
from pathlib import Path

import torch

from permutation_bench import configure, permutations, CTX, replay, capture

BEGIN=640
END=16000
WIDTH=END-BEGIN


def test(layer):
    host,perms=permutations(layer)
    other=host.flip(1).contiguous()
    score=host.cuda().contiguous()
    ranks=torch.arange(WIDTH,device=score.device,dtype=torch.int32).view(1,-1).expand(4,-1).contiguous()
    records={}
    callbacks={}
    data={}
    graphs={}
    for width in (1,4,32,128):
        name=str(width)
        n=WIDTH//width
        starts=(ranks[:,:n]*width+BEGIN).contiguous()
        col=torch.arange(width,device=score.device,dtype=torch.int32)
        tmp=torch.empty((4,n),device=score.device,dtype=torch.int32)
        dst=torch.arange(CTX,device=score.device,dtype=torch.int32).expand(4,-1).contiguous()
        def task(w=width,index=starts,buf=tmp,loc=dst,offsets=col):
            keys=score if w==1 else score.view(4,-1,w).amax(2)
            ix=torch.argsort(keys,dim=1,stable=True)
            buf.scatter_(1,ix,index)
            if w==1:
                loc[:,BEGIN:END].copy_(buf)
            else:
                loc[:,BEGIN:END].view(4,-1,w).copy_(buf[:,:,None]+offsets)
        def check(probs,w=width,loc=dst):
            keys=probs.view(4,-1,w).amax(2)
            expected=keys.argsort(dim=1,stable=True).argsort(dim=1)
            full=torch.arange(CTX).expand(4,-1).contiguous().int()
            full[:,BEGIN:END]=(expected[:,:,None]*w+BEGIN+torch.arange(w)).flatten(1)
            got=loc.cpu()
            assert torch.equal(full,got),(name,w,int((full!=got).sum()))
            if probs is host:
                assert torch.equal(got.long().argsort(dim=1),perms["move"+str(w)])
        task()
        check(host)
        callbacks[name]=task,check
        data[name]=(dst,starts,col,tmp)
        graphs[name]=capture(task)
    for x in (other,host):
        score.copy_(x)
        for tag,graph in graphs.items():
            data[tag][0][:,BEGIN:END].fill_(-1)
            graph.replay()
            callbacks[tag][1](x)
    times=replay(graphs)
    for t,v in times.items():
        callbacks[t][1](host)
        records[t]=v
    print("RANKS",layer,{w:round(t["ms"]*1000,1) for w,t in times.items()},flush=True)
    return dict(timing=records,signals=2,source=hashlib.sha256(host.numpy().tobytes()).hexdigest())


if __name__=="__main__":
    configure()
    torch.set_num_threads(3)
    report=dict(board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                input_ready=True,sorting_only=True,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for layer in (0,47):
            report["rows"][layer]=test(layer)
        Path("ranking.json").write_text(json.dumps(report,allow_nan=False))
