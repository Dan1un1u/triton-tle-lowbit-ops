"""Screen a *numerical* change: keep a 64-row exponent bank in head order.

These are saved device inputs, before sparse repair. Only compare surviving
rows. In particular the L2 below is not a same-contract acceptance result.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import os
import json
import torch
from boundary import configure
from pv_features import recent_layer
import compact_full as full
import cohort_buckets
import cohort_plan_position64 as cal
from compact_live import _select_repairs_vectorized


def count(plan):
    return sum(len(x) for win,x in plan)


def make_frame(src):
    f=torch.load(src,map_location="cpu",weights_only=True)
    q=f["q"].transpose(0,1).contiguous().cuda().transpose(0,1)
    k=f["k"].contiguous().cuda()
    v=f["v"].contiguous().cuda()
    qs=f["qs"].contiguous().cuda()
    ks=f["ks"].contiguous().cuda()
    assert q.dtype==k.dtype==torch.int8 and v.dtype==torch.bfloat16
    assert not q.is_contiguous() and q.transpose(0,1).is_contiguous()
    assert qs.dtype==ks.dtype==torch.float32
    return f,(q,k,v,qs,ks)


def prepare(tensors,layer,mode):
    ctx=tensors[1].shape[1]
    out=torch.empty((8192,32,128),device="cuda",dtype=torch.bfloat16)
    guard=torch.empty((16,32),device="cuda",dtype=torch.int32)
    old=cohort_buckets.bucket_cohorts
    def inplace(maxima,masses,bins=256,*,vector=True):
        order,inverse=cal._identity_plan(maxima.device,torch.cuda.current_stream().cuda_stream)
        centers=maxima+torch.log((masses*.99).clamp_min(1.)/.055)
        return order,inverse,centers,None
    if mode=="head":
        cohort_buckets.bucket_cohorts=inplace
    try:
        work=full.build_compact(*tensors,out,guard,"p800_compact_writeback_bank_anchor",
                         certified_v_gain=True,refine_peak=recent_layer(layer,ctx),layer=layer)
        work()
    finally:
        cohort_buckets.bucket_cohorts=old
    plan=_select_repairs_vectorized(guard.cpu())
    return work,out,guard,plan


def inspect(idx,src):
    f,x=make_frame(src)
    n=x[1].shape[1]
    assert n==(idx//48+1)*8192 and n<=16384
    orig=prepare(x,idx%48,"base")
    center,inverse=orig[0].shift_reference
    assert torch.equal(inverse.cpu().flatten(),f["inverse"].flatten()),idx
    assert torch.equal(center.cpu().flatten().repeat_interleave(64),f["center"].flatten()),idx
    assert count(orig[3])==count(f["repair_plan"]),(idx,orig[3],f["repair_plan"])
    orig_out=orig[1].cpu()
    orig_ok=torch.ones((8192,32),dtype=torch.bool)
    def exclude(plan):
        for win,tiles in plan:
            for head,part in tiles:
                orig_ok[win+part*128:win+(part+1)*128,head]=False
    exclude(orig[3])
    baseline=orig_out[orig_ok].float()
    target=f["output"].view_as(orig_out)[orig_ok].float()
    base_err=float((baseline-target).norm()/target.norm().clamp_min(1.e-25))
    assert base_err==0.,(idx,base_err)
    other=prepare(x,idx%48,"head")
    exclude(other[3])
    baseline=orig_out[orig_ok].float()
    alt=other[1].cpu()[orig_ok].float()
    assert torch.isfinite(alt).all()
    diff=(baseline-alt).norm()
    r=float(diff/baseline.norm().clamp_min(1.e-25))
    item=dict(repairs=count(orig[3]),new=count(other[3]),direct_rows=int(orig_ok.sum()),
              pre_repair_cross_l2=r,matched_source=base_err)
    print("PX_ID",idx,round(100*r,4),item["repairs"],item["new"],flush=True)
    return item


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--indices",nargs="+",type=int,default=list(range(96)))
    a=p.parse_args()
    assert not a.output.exists()
    doc=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],rows={})
    worker=configure()
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            doc["rows"][idx]=inspect(idx,Path(f"/states/tail-layer-{idx}.pt"))
            a.output.write_text(json.dumps(doc,allow_nan=False)+"\n")
