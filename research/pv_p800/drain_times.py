"""Fenced drain timing. This is not the raw production throughput."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import os

import torch
import pv_features as cfg
from probe_history import setup, full, cal, SYMBOL, NATIVE, STEM, SdnnKernel, _mixed_launch, measure
from check_mixed_stripes_k512 import _task_order


def distribution(x):
    a=x.to(torch.float64)
    return dict(median=float(a.median()), mean=float(a.mean()), p05=float(a.quantile(.05)),
                p95=float(a.quantile(.95)))


def durations(ticks,order):
    t=ticks[order<0]
    assert len(t)==224 and (ticks[order>=0]==-1).all() and (t[:,33:]==-1).all()
    assert (t[:,:33]>0).all()
    ready,begin,finish,signal=t[:,:8],t[:,8:16],t[:,16:24],t[:,25:33]
    assert (ready<=begin).all() and (begin<finish).all() and (finish[:,7]<=t[:,24]).all()
    assert (ready.diff()>0).all() and (begin[:,1:]>=finish[:,:-1]).all() and (signal.diff()>0).all()
    age=t[:,24]-ready[:,0]
    service=(finish-begin).sum(1)
    idle=age-service
    assert (idle>=0).all()
    return dict(pairs=len(t),first_to_exit=distribution(age),store_cycles=distribution(service),
                wait_and_join=distribution(idle),first_to_last_ready=distribution(ready[:,7]-ready[:,0]),
                first_to_last_publish=distribution(signal[:,7]-signal[:,0]),
                store_finish=[distribution(finish[:,j]-ready[:,0]) for j in range(8)],
                issued=[distribution(signal[:,j]-signal[:,0]) for j in range(8)])


def run(layer):
    source=Path("/states")/f"tail-layer-{layer}.pt"
    frame=torch.load(source,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(frame[z].cuda() for z in ("q","k","v","qs","ks"))
    ctx=k.shape[1]
    assert q.dtype==k.dtype==torch.int8 and ctx==32768
    order=_task_order(q.device,ctx,224)
    ticks=torch.full((len(order),40),-1,device=q.device,dtype=torch.int64)
    probe="p800_pv_drain_clock"
    ops={"production":SdnnKernel(STEM,Path("long_variant")/(STEM+".xpubin")),
         "fenced":SdnnKernel(probe,Path(probe+".xpubin"))}
    report=dict(source=sha256(source.read_bytes()).hexdigest(),
                hashes={key:sha256(op.blob).hexdigest() for key,op in ops.items()})
    original=full._native_kernel
    dst=torch.empty((8192,32,128),dtype=torch.bfloat16,device=q.device)
    flags=torch.empty((16,32),dtype=torch.int32,device=q.device)
    scratch={}
    cal.HEAD_ROWS=cfg.direct_heads(layer%48)
    def loader(symbol,device):
        if symbol!=NATIVE:
            return original(symbol,device)
        def launch(*args,clusters,cores):
            extra=(ticks,) if tag=="fenced" else ()
            ops[tag](*args,*extra,clusters=clusters,cores=cores)
            scratch.update(num=args[6],mass=args[7],peak=args[9])
        return _mixed_launch(launch,device,ctx,224)

    def call(mode):
        nonlocal tag
        tag=mode
        matrix(args)
    tag="production"
    full._native_kernel=loader
    try:
        execute=full.build_compact(q,k,v,qs,ks,dst,flags,SYMBOL,certified_v_gain=True,
                          layer=layer%48,refine_peak=cfg.recent_layer(layer%48,ctx))
    finally:
        full._native_kernel=original
    ready,matrix,*_=execute.stages
    args=ready(prepare=True)
    for mode in ops:
        tag=mode
        execute(prepare=True)
        torch.cuda.synchronize()
        tensors={k:x.cpu().view(torch.int32).clone() for k,x in dict(out=dst,flags=flags,**scratch).items()}
        if tag=="production":
            base=tensors
        else:
            report["equal"]={k:torch.equal(base[k],tensors[k]) for k in tensors}
            assert all(report["equal"].values())
    report["timing"]=measure({name:lambda label=name:call(label) for name in ops})
    report["cycles"]=durations(ticks.cpu(),order.cpu())
    print("DRAIN",layer,report["cycles"]["first_to_exit"],flush=True)
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert not a.out.exists()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    data=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12])
    for i in (144,191):
        data[i]=run(i)
    a.out.write_text(json.dumps(data,allow_nan=False))
