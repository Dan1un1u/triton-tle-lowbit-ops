"""Capture matched V pressure under the SDNN hardware sampler. Never time a model."""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import torch
import release_test as core
from load_sweep import ARMS
from mixed_stripe_grid import _task_order


def trial(traces, source):
    assert os.environ.get("XPU_ENABLE_PROFILER_TRACING")=="1"
    index=147
    context=32768
    order=_task_order("cpu",context,224,512)
    ops={name:core.SdnnKernel(core.STEM,Path("stress",name+".xpubin")) for name in ARMS}
    asserts={k:sha256(op.blob).hexdigest() for k,op in ops.items()}
    assert len(set(asserts.values()))==len(ARMS)
    frames={}
    wave={}
    def waves(arms):
        for name,items in (("paired",order[order<0]),("single",order[order>=0])):
            start=(items.numel()-12)//2
            sub=items[start:start+12]
            assert len(sub)==12
            active=sub.contiguous().cuda()
            frames[name]=sub.tolist()
            for tag in ARMS:
                op=ops[tag]
                def call():
                    values,cores=wave["values"],wave["cores"]
                    op(*values[:11],active,values[12],12,0,*values[15:],clusters=12,cores=cores)
                call()
                torch.cuda.synchronize()
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    call()
                g.replay()
                torch.cuda.synchronize()
                with torch.cuda.nvtx.range(f"P800_K640_WAVE_{tag.upper()}_{name.upper()}"):
                    for _ in range(12):
                        g.replay()
                    torch.cuda.synchronize()
        # The caller prints timing for ordinary replays. Return no fictitious
        # graph times; these are separate tagged launches, not full timings.
        return core_time(arms)
    def tap(tag):
        def f(*a,clusters,cores):
            if a[14]==0:
                wave.update(values=a,cores=cores)
            ops[tag](*a,clusters=clusters,cores=cores)
        return f
    core_time=core.measure
    core.measure=waves
    core.setup()
    core.full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    with torch.cuda.stream(torch.cuda.Stream()):
        rec=core.check(index,source/f"tail-layer-{index}.pt",{k:tap(k) for k in ARMS})
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                index=index,order=frames,binaries=asserts,info=rec)
    traces.write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    trial(Path("sweep_wave.json"),Path(sys.argv[1]))
