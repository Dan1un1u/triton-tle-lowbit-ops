"""Graph replay of actual phase boundaries. Do not sum micro-graphs to claim savings."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics

import torch
from boundary import prepare, configure, CONTEXTS
from probe_history import measure, STEM


def replay(graphs):
    durations={name:[] for name in graphs}
    labels=list(graphs)
    for i in range(11):
        shift=i%len(labels)
        for tag in labels[shift:]+labels[:shift]:
            s,e=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            s.record()
            graphs[tag].replay()
            e.record()
            e.synchronize()
            durations[tag].append(s.elapsed_time(e))
    return {k:dict(ms=statistics.median(v),samples_ms=v) for k,v in durations.items()}


def phases(ctx):
    graphs,check,kept,owners,verify,meta=prepare(ctx,0)
    task=graphs["custom"]
    launch=task.known["launch"]
    args=task.known["keep"]
    page=task.known["page_inputs"]
    parts={"joined":task,"page_assembly":task.pages,"attention":task.attention,"vendor":graphs["fp16"]}
    if task.repair is not None:
        parts["repair"]=task.repair
    initial=replay(parts)
    task.with_host()
    check()
    # Use only one exact set of formed operands for all measurements.
    ready,mac,guard,_,post=launch.stages
    packet=ready()
    calibration=inspect.getclosurevars(ready).nonlocals["make"]
    def full():
        inputs=ready()
        mac(inputs)
        guard(inputs)
        post(inputs)
    full()
    if task.repair is not None:
        task.repair.replay()
    check()
    timings=measure(dict(core=lambda:mac(packet),guard=lambda:guard(packet),
                         normalize=lambda:post(packet),anchors=lambda:ready(),
                         calibrate=calibration.calibrate,restage=lambda:ready(prepare=True),
                         compute=full))
    # Verify against the original once more. The graph owns the original
    # addresses while Python may allocate new staging tensors.
    full()
    if task.repair is not None:
        task.repair.replay()
    check()
    task.with_host()
    check()
    print("PHASE_US",ctx,{k:round(v["ms"]*1000.,1) for k,v in {**initial,**timings}.items()},flush=True)
    return dict(joined=initial,same_operands=timings,repairs=meta["repairs"],equal=True)


if __name__=="__main__":
    worker=configure()
    result=dict(board=hashlib.sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                binary=hashlib.sha256((Path("long_variant")/(STEM+".xpubin")).read_bytes()).hexdigest(),
                contexts={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in CONTEXTS:
            result["contexts"][n]=phases(n)
            Path("phases.json").write_text(json.dumps(result,allow_nan=False))
