"""Separate instrumented replays. Never used for the reported end-to-end latency."""
import argparse
import json
from pathlib import Path
import os

import torch
from graph import read, parts, digest, time_graphs
from instrument import LABELS
from runtime import Workspace
from trial import check_build, diff


def report_ticks(raw, joint, closed=False, late=False):
    active=raw.cpu().view(-1,16)
    active=active[active[:,11]>0]
    totals=active.double().sum(0)
    assert len(active) and totals[:11].sum()>0
    times={k:round(float(t/totals[11]),2) for k,t in zip(LABELS,totals)}
    if joint:
        times["qk_vwait_pv_joinqk"]=times.pop("join_qk")
        for k in ("qk_issue","wait_value","pv_issue"):
            del times[k]
    if closed:
        times["softmax_and_rebase"]=times.pop("softmax")
        times["release_v"]=times.pop("join_pv_release")
        times["between_release_and_pack"]=times.pop("rebase")
        if joint:
            times["qk_vwait_pv_drain_both"]=times.pop("qk_vwait_pv_joinqk")
        else:
            times["qk_including_drain"]=times.pop("qk_issue")
            times["pv_including_drain"]=times.pop("pv_issue")
            times["after_pv"]=times.pop("join_qk")
    if late and joint:
        assert times.pop("qk_vwait_pv_drain_both")==0 and times.pop("scale")==0
        times["qk_vwait_pv_scale_softmax_and_rebase"]=times.pop("softmax_and_rebase")
    return dict(ticks_per_page=times,warps=len(active))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("history",type=Path)
    p.add_argument("tail",type=Path)
    p.add_argument("probes",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--repeats",type=int,default=21)
    p.add_argument("--layer",type=int,default=47)
    a=p.parse_args()
    data=read(32768,a.layer)
    ops={}
    stats={}
    for suffix in ("","-jointclock","-serial-clock"):
        name=a.history.name+suffix
        here=(a.probes/name) if suffix else a.history
        hb,tb=check_build(here),check_build(a.tail)
        history,tail=here/"candidate.so",a.tail/"candidate.so"
        ws=Workspace(data,history,tail,name)
        assert [digest(Path(so._name)) for so,_ in ws.parts]==[hb["candidate.so"],tb["candidate.so"]]
        out=torch.empty_like(data[0].codes,dtype=torch.bfloat16)
        if suffix:
            count=ws.state.numel()
            ws.state=torch.zeros(count+32*272*4*16,device=out.device,dtype=torch.float32)
            ticks=ws.state[count:].view(-1,16)
        ws.run(out)
        assert torch.isfinite(out).all()
        entry=stats[name]=parts(history)[2]
        entry["sha256"]=[hb["candidate.so"],tb["candidate.so"]]
        if suffix:
            entry.update(report_ticks(ticks,suffix=="-jointclock","join" in name.split("-"),"postexp" in name.split("-")))
            entry["l2_vs_plain"]=diff(out,reference)
            assert entry["l2_vs_plain"]<1.e-4
        else:
            reference=out.clone()
            ops.update(calibrate=ws.calibrate,stage=ws.stage,
                       causal_merge=lambda w=ws,y=out:w.launch(1,y),
                       combined=lambda w=ws,y=out:w.run(y))
        ops[name]=lambda w=ws,y=out:w.launch(0,y)
    timings=time_graphs(ops,a.repeats)
    for k,v in stats.items():
        print(k,v.get("ticks_per_page"),v["resources"],v["occupancy"])
    print(timings["median_ms"])
    record=dict(diagnostic_only=True,gpu=os.environ["PV_GPU"],layer=a.layer,
                context=32768,meta=stats,**timings)
    a.output.write_text(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
