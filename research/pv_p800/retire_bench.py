"""Graph replay of K640 variants with identical work and different release order."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
import pv_features as cfg
from probe_history import setup, full, measure, cal, SYMBOL, NATIVE, STEM, SdnnKernel, _mixed_launch
from compact_live import _select_repairs_vectorized


def measure_layer(idx,directory,kernels):
    path=directory/f"tail-layer-{idx}.pt"
    src=torch.load(path,weights_only=True,map_location="cpu")
    ctx=8192*(1+idx//48)
    assert ctx in (24576,32768)
    q,k,v,qs,ks=(src[t].cuda() for t in ("q","k","v","qs","ks"))
    assert k.size(1)==ctx and q.dtype==k.dtype==torch.int8
    layer=idx%48
    cal.HEAD_ROWS=cfg.direct_heads(layer)
    out=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    state={}
    previous=full._native_kernel
    def patch(name,device):
        if name!=NATIVE:
            return previous(name,device)
        def call(*args,clusters,cores):
            assert args[12]==0
            state["scratch"]=[args[i]for i in (6,7,9)]
            kernels[state["arm"]](*args,clusters=clusters,cores=cores)
        return _mixed_launch(call,device,ctx,224)
    full._native_kernel=patch
    try:
        compute=full.build_compact(q,k,v,qs,ks,out,flags,SYMBOL,layer=layer,
            certified_v_gain=True,refine_peak=cfg.recent_layer(layer,ctx))
    finally:
        full._native_kernel=previous
    ready,mac,guard,_,norm=compute.stages
    args=ready(prepare=True)
    def invoke(t):
        state["arm"]=t
        mac(args)
    invoke("ordinary")
    scratch=state["scratch"]
    def copy(tag):
        for x in scratch:
            x.view(torch.int32).fill_(0x7fc15221)
        flags.fill_(-1)
        out.view(torch.int16).fill_(0x7f85)
        invoke(tag)
        guard(args)
        norm(args)
        vals=[x.cpu().view(torch.int32) for x in (*scratch,flags,out)]
        assert all(not (x==0x7fc15221).any() for x in vals[:3])
        assert not (vals[-1].view(torch.int16)==0x7f85).any()
        return vals
    def audit(baseline):
        for tag in kernels:
            if tag=="ordinary":
                continue
            for j,(x,y) in enumerate(zip(copy(tag),baseline)):
                assert torch.equal(x,y),(tag,idx,j,int((x!=y).sum()))
    baseline=copy("ordinary")
    audit(baseline)
    order=list(kernels)
    start=idx%len(order)
    timed=measure({tag:lambda name=tag:invoke(name)for tag in order[start:]+order[:start]})
    audit(baseline)
    tiles=sum(len(t) for _,t in _select_repairs_vectorized(flags.cpu()))
    print("RELEASE",idx,tiles,*[round(timed[x]["ms"],5)for x in kernels],flush=True)
    return dict(source=sha256(path.read_bytes()).hexdigest(),before_after=True,timing=timed,tiles=tiles)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--states",type=Path,default=Path("/states"))
    p.add_argument("--indices",nargs="+",type=int,default=list(range(96,192)))
    p.add_argument("--modes",nargs="+",default=["ordinary","pv","qk","both"])
    p.add_argument("--out",type=Path,required=True)
    opt=p.parse_args()
    assert not opt.out.exists() and opt.modes[0]=="ordinary" and len(set(opt.modes))==len(opt.modes)
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    ops={n:SdnnKernel(STEM,Path("arms",n+".xpubin"))for n in opt.modes}
    hashes={n:sha256(op.blob).hexdigest() for n,op in ops.items()}
    assert len(set(hashes.values()))==len({op.function.value for op in ops.values()})==len(ops)
    assert hashes["ordinary"].startswith("d7022af7")
    report=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
               symbols=hashes,source=STEM,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in opt.indices:
            report["rows"][idx]=measure_layer(idx,opt.states,ops)
            opt.out.write_text(json.dumps(report,allow_nan=False))
