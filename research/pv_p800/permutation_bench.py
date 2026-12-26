"""Cost of scattering KV and scales while expanding physical P800 pages.

Physical snapshot traffic only. Permutations come from a different captured
trajectory and use precomputed scores, so this cannot be used to report final
Attention quality or end-to-end time. It measures the opportunity before
paying for prediction, calibrator and repair changes.
"""
from argparse import ArgumentParser
import hashlib
import json
import os
from pathlib import Path

import torch
from boundary import candidate, configure, capture
from block_times import replay
from expand_paged_kv import expand_paged_kv
from reorder1 import reorder1
from reorder4 import reorder4

CTX=32768


def permutations(layer,stride=512):
    src=torch.load(f"/states/tail-layer-{96+layer}.pt",map_location="cpu",weights_only=True)
    assert src["layer"]==layer and src["q"].shape==(32,8192,128) and src["k"].shape==(4,24576,128)
    positions=torch.arange(stride-1,8192,stride)
    scores=[]
    for h in range(4):
        sel=src["q"][8*h:8*h+8,positions].reshape(-1,128).contiguous()
        scale=src["qs"].reshape(32,8192)[8*h:8*h+8,positions].reshape(-1,1)
        product=torch._int_mm(sel,src["k"][h,640:16000].T)
        assert product.dtype==torch.int32
        prob=torch.softmax(product.float()*scale*src["ks"][h,640:16000].view(1,-1),1)
        scores.append(prob.mean(0))
    x=torch.stack(scores)
    assert torch.isfinite(x).all()
    identity=torch.arange(CTX).expand(4,-1).contiguous()
    table={"stock":identity,"id1":identity,"id4":identity}
    for w in (1,4,32,128):
        z=identity.clone()
        idx=x.view(4,-1,w).amax(2).argsort(dim=1,stable=True)
        z[:,640:16000]=640+(idx.unsqueeze(-1)*w+torch.arange(w)).reshape(4,-1)
        assert torch.equal(z.sort(1).values,identity)
        table["move"+str(w)]=z
    return x,table


def ranking(score,w,loc):
    n=15360//w
    index=(torch.arange(n,device=score.device,dtype=torch.int32)*w+640).expand(4,-1).contiguous()
    buf=torch.empty_like(index)
    offsets=torch.arange(w,device=score.device,dtype=torch.int32)
    def apply():
        keys=score if w==1 else score.view(4,-1,w).amax(2)
        ix=torch.argsort(keys,dim=1,stable=True)
        buf.scatter_(1,ix,index)
        if w==1:
            loc[:,640:16000].copy_(buf)
        else:
            loc[:,640:16000].view(4,-1,w).copy_(buf[:,:,None]+offsets)
    return apply


def one(layer,joined):
    last=Path(f"/pages/c32768-l{layer}.pt")
    f=torch.load(last,map_location="cpu",weights_only=True)
    assert int(f["context"])==CTX and f["enable_te"]
    tensors=tuple(f[key].cuda() for key in ("q","k","v"))
    ids=f["table"][0,:CTX//128].long().contiguous().cuda()
    assert ids.unique().numel()==256
    slots=(ids[-64:,None]*128+torch.arange(128,device="cuda")).flatten()
    job,out,audit,_,_=candidate(f,tensors,ids,slots,layer,vector=True,token_layout=True)
    job.with_host()
    audit()
    cache=job.known["page_inputs"][3]
    score,order=permutations(layer)
    gpu=score.contiguous().cuda()
    if joined:
        for w in (1,4,32,128):
            order['sort'+str(w)]=order['move'+str(w)]
    functions={}
    inverses={}
    data={}
    graphs={}
    marks={}
    for label,perm in order.items():
        inverse=perm.argsort(dim=1).int().contiguous()
        if label.endswith("1"):
            calls,extra=reorder1,(inverse.cuda(),)
        elif label=="stock":
            calls,extra=expand_paged_kv,()
        else:
            assert torch.equal(inverse.view(4,-1,4),inverse[:,::4,None]+torch.arange(4))
            calls,extra=reorder4,(inverse.cuda(),)
        history,causal=[torch.empty_like(t)for t in job.known["pv"]]
        keys=torch.empty_like(job.known["keep"][1])
        sort=None
        if label.startswith("sort"):
            inverses[label]=extra[0]
            sort=ranking(gpu,int(label[4:]),extra[0])
        def work(fn=calls,terms=extra,h=history,c=causal,k=keys,name=label,prepare=sort):
            if prepare is not None:
                prepare()
            ks,vs,v=fn(*cache,ids,h,c,k,*terms)
            data[name]=(k,ks,vs,v,h,c)
        functions[label]=work
        graphs[label]=capture(work)
        marks[label]=hashlib.sha256(perm.numpy().tobytes()).hexdigest()
    # The reference does not include uninitialized padding beyond active rows.
    def snapshot(name):
        k,ks,vs,v,h,c=data[name]
        return tuple(t.cpu().contiguous() for t in (k,ks,vs,v,h[:,:CTX],c[:,:CTX-(h.size(1)-c.size(1))]))
    baseline=snapshot("stock")
    def check():
        for label,graph in graphs.items():
            for t in data[label]:
                t.view(torch.uint8).fill_(0xa9)
            if label in inverses:
                inverses[label][:,640:16000].fill_(640)
            graph.replay()
            rec=snapshot(label)
            for i,(x,y) in enumerate(zip(rec,baseline)):
                if i<5:
                    y=y[torch.arange(4)[:,None],order[label]]
                assert torch.equal(x.view(torch.uint8),y.contiguous().view(torch.uint8)),(label,layer,i)
    check()
    times=replay(graphs)
    check()
    job.with_host()
    audit()
    print("MOVES",layer,{k:round(v["ms"]*1000,2)for k,v in times.items()},flush=True)
    report=dict(source=hashlib.sha256(last.read_bytes()).hexdigest(),permutations=marks,
                check_twice=True,timing=times)
    return report


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--precomputed-only",action="store_true")
    joined=not parser.parse_args().precomputed_only
    dst=Path("joined-permute.json" if joined else "permute.json")
    assert not dst.exists()
    configure()
    torch.set_num_threads(3)
    result=dict(board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                programs={s:hashlib.sha256(Path(s).read_bytes()).hexdigest()for s in
                          ("expand_paged_kv_tle.xpu","reorder1_tle.xpu","reorder4_tle.xpu")},rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (0,47):
            result["rows"][i]=one(i,joined)
            dst.write_text(json.dumps(result,allow_nan=False))
