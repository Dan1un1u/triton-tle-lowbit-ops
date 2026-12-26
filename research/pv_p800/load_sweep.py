"""Laboratory-only V-fetch pressure. Re-read real panels before the same consume.

The repeats deliberately keep the original DMA locks and fences. This
perturbs movement *and* service time on the DMAI path. Extra logical reads
are not extra HBM transactions unless confirmed by independent counters.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median

ARMS=("pinned","V2","V3","V5")


def emit(path):
    cfg=(path/"p800_pv_config.hpp").read_text()
    assert "#define PV_LOCAL 0\n" in cfg and "#define PV_POLICY 29\n" in cfg
    src=(path/"p800_history_640_depth3.xpu").read_text()
    pipe=(path/"p800_pv_pipeline.hpp").read_text()
    anchor='#include "p800_pv_pipeline.hpp"'
    fp="        load_pv_tile(v,live);\n"
    low="        lock(load_engine);\n        __builtin_xpu_dma_cfg(4,1,bits(v_gain),0);"
    assert src.count(anchor)==2 and pipe.count(low)==1 and pipe.count(fp)==1
    i=pipe.index(low)
    j=pipe.index("        if (!PV_LOCAL || PV_DUAL_COST>=3) wait(v_space);", i)
    integer=pipe[i:j]
    assert integer.count("__builtin_xpu_xfence()")==1
    for name in ARMS[1:]:
        count=int(name[1:])
        alternate=pipe.replace(integer,integer*count).replace(fp,fp*count)
        (path/f"probe_{name}.xpu").write_text(src.replace(anchor,alternate))


def profile(arms,idx,n):
    import torch
    assert set(arms)==set(ARMS)
    samples={k:{} for k in arms}
    graphs={}
    for k,f in arms.items():
        f()
        torch.cuda.synchronize()
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            f()
        g.replay()
        torch.cuda.synchronize()
        graphs[k]=g
    for b in range(4):
        for j in (0,1,3,2):
            k=ARMS[(b+j)%4]
            graph=graphs[k]
            graph.replay()
            torch.cuda.synchronize()
            x,y=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            key=f"PV_K640_BW_{idx}_{b}_{k}"
            with torch.cuda.nvtx.range(key):
                x.record()
                for _ in range(n):
                    graph.replay()
                y.record()
                y.synchronize()
            samples[k][key]=x.elapsed_time(y)
            print("PRESSURE",key,samples[k][key],flush=True)
    return {k:dict(ms=median(track.values())/n,marked_ms=track) for k,track in samples.items()}


def run(cfg):
    import torch
    import release_test as core
    assert int(os.environ["XPU_ENABLE_PROFILER_TRACING"])==int(cfg.profile)
    core.setup()
    core.full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    ops={k:core.SdnnKernel(core.STEM,Path("stress",k+".xpubin")) for k in ARMS}
    digests={k:sha256(op.blob).hexdigest() for k,op in ops.items()}
    assert len({op.function.value for op in ops.values()})==len(set(digests.values()))==len(ARMS)
    result=dict(board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12],
                profile=cfg.profile,binaries=digests,rows={},rep=cfg.repeat if cfg.profile else 9)
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in cfg.indices:
            if cfg.profile:
                core.measure=lambda arms:profile(arms,idx,cfg.repeat)
            result["rows"][idx]=core.check(idx,cfg.input/f"tail-layer-{idx}.pt",ops)
            cfg.out.write_text(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    ap=ArgumentParser(description=__doc__)
    ap.add_argument("--generate",type=Path)
    ap.add_argument("--input",type=Path)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--indices",nargs="+",type=int,default=[99,147,166])
    ap.add_argument("--repeat",type=int,default=4)
    ap.add_argument("--profile",action="store_true")
    args=ap.parse_args()
    if args.generate:
        emit(args.generate)
    else:
        run(args)
