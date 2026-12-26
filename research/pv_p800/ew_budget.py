"""Controlled EW x PV experiment on full, identical captured layer inputs.

Same K640 production symbol, TLE guard, sorted Q, V packing and page history.
Only the EW implementation changes between binaries. Both binaries select a
zero budget or the deployed interval table in the same invocation. Always
measure main and repaired calls independently. Never use as model timings.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os

import torch
from bank_replay import delta
from probe_history import full, SYMBOL, NATIVE, STEM, cal, setup, measure, SdnnKernel, _mixed_launch
from compact_live import _select_repairs_vectorized
from pv_features import direct_heads, recent_layer, budget_matrix, POLICY
from pv_repair import grouped

ARMS = ("ew32_fp","ew32_pv","ew16_fp","ew16_pv")


def run(file,index,kernels):
    state = torch.load(file,map_location="cpu",weights_only=True)
    q,k,v,qs,ks=(state[name].cuda() for name in ("q","k","v","qs","ks"))
    ctx=k.size(1)
    assert ctx in (24576,32768) and ctx==(index//48+1)*8192
    layer=index%48
    assert POLICY==29
    assert q.dtype==k.dtype==torch.int8
    y=torch.empty((8192,32,128),device=q.device,dtype=torch.bfloat16)
    flags=torch.empty((16,32),device=q.device,dtype=torch.int32)
    cal.HEAD_ROWS=direct_heads(layer)
    original=full._native_kernel
    hook={"arm":"ew16_pv"}
    def select(symbol,device):
        if symbol!=NATIVE:
            return original(symbol,device)
        def call(*args,clusters,cores):
            assert args[12]==0
            hook["ctrl"]=args[-1]
            hook["raw"]=args[6],args[7],args[9]
            kernels[hook["arm"][:4]](*args,clusters=clusters,cores=cores)
        return _mixed_launch(call,device,ctx,224)
    full._native_kernel=select
    try:
        work=full.build_compact(q,k,v,qs,ks,y,flags,SYMBOL,layer=layer,
                                certified_v_gain=True,refine_peak=recent_layer(layer,ctx))
    finally:
        full._native_kernel=original
    ready,core,guard,_,finish=work.stages
    operands=ready(prepare=True)
    core(operands)
    ctrl=hook["ctrl"]
    assert list(ctrl[8:].cpu().tolist())==list(budget_matrix(29)[layer])
    budgets={"fp":torch.zeros_like(ctrl[8:]),"pv":ctrl[8:].clone()}
    packed=[int(w) for w in budgets["pv"].cpu().tolist()]
    # One device-to-device copy of four control words is included in
    # every arm. Only those four words change at runtime.
    def launch(label):
        hook["arm"]=label
        ctrl[8:].copy_(budgets[label[5:]])
        core(operands)
    def execute(label,ref=None):
        for t in hook["raw"]:
            t.view(torch.int32).fill_(0x7fc13579)
        y.view(torch.int16).fill_(0x7f85)
        flags.fill_(-1)
        launch(label)
        guard(operands)
        finish(operands)
        raw_flags=flags.cpu()
        assert not (raw_flags<0).any()
        plan=_select_repairs_vectorized(raw_flags)
        writer=grouped(q,k,v,qs,ks,plan,y,bucketed=True) if plan else None
        if writer:
            writer()
        out=y.cpu()
        assert torch.isfinite(out).all()
        raw=[t.cpu().contiguous().view(torch.int32) for t in hook["raw"]]
        assert all(not (a==0x7fc13579).any() for a in raw)
        if ref is not None:
            assert torch.equal(ref[0],out) and torch.equal(ref[1],raw_flags)
            assert all(torch.equal(a,b) for a,b in zip(raw,ref[2]))
        return (out,raw_flags,raw),writer,plan
    jobs={}
    snapshots={}
    report={}
    for label in ARMS:
        saved,writer,plan=execute(label)
        snapshots[label]=saved
        out=saved[0]
        report[label]=dict(
            repaired=sum(len(t) for _,t in plan),
            vs_ew32_fp=delta(out,snapshots["ew32_fp"][0]),
            vs_same_ew_fp=delta(out,snapshots[label[:4]+"_fp"][0]))
        def repaired(arm=label,f=writer):
            launch(arm)
            guard(operands)
            finish(operands)
            if f is not None:
                f()
        jobs[label+"_core"]=lambda arm=label:launch(arm)
        jobs[label+"_repaired"]=repaired
    order=list(jobs)
    off=index%len(order)
    timing=measure({key:jobs[key] for key in order[off:]+order[:off]})
    for label in reversed(ARMS):
        execute(label,snapshots[label])
    for mode in ("fp","pv"):
        report["ew16_"+mode]["vs_same_pv_ew32"]=delta(
            snapshots["ew16_"+mode][0],snapshots["ew32_"+mode][0])
    logging={k:round(timing[k+"_core"]["ms"],4) for k in ARMS}
    print("EW_BUDGET",index,logging,flush=True)
    return dict(controls=packed,same_input=True,repeat_exact=True,accuracy=report,timing=timing)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("joint.json"))
    p.add_argument("--indices",type=int,nargs="+",default=list(range(96,192)))
    args=p.parse_args()
    setup()
    full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    stems={"ew16":Path("long_variant")/(STEM+".xpubin"),"ew32":Path("contrast")/(STEM+".xpubin")}
    kernels={k:SdnnKernel(STEM,path) for k,path in stems.items()}
    binary={k:sha256(x.blob).hexdigest() for k,x in kernels.items()}
    assert len({op.function.value for op in kernels.values()})==len(set(binary.values()))==2
    data=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
              binaries=binary,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in args.indices:
            data["rows"][i]=run(args.input/f"tail-layer-{i}.pt",i,kernels)
            args.out.write_text(json.dumps(data,allow_nan=False))
