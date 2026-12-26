"""Measure only the marginal costs of applying the affine map and loading history.

The two negative controls deliberately return incomplete results. Never deploy them.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[2]


def build(src,out):
    from seal import manifest,read
    assert src.name=="epi14-g1x0" and manifest(src)==read(src/"build.json")
    out.mkdir()
    for name in ["affine_off","tail_only"]:
        d=out/name
        d.mkdir()
        for f in manifest(src):
            if f.endswith((".mu",".hpp")):
                shutil.copyfile(src/f,d/f)
        h=d/"mixed_mainloop.hpp"
        source=h.read_text()
        i=source.index("      auto coord = thr_mma_pv.partition_C",source.index("auto lse = softmax.tail"))
        j=source.index("      return make_tuple(acc_pv, lse);",i)
        s=source[:i]+source[j:]
        if name=="tail_only":
            test="const bool has_history = first_tile != 0 && group < ceil_div(q_count, QueryGroup);"
            assert s.count(test)==1
            s=s.replace(test,"const bool has_history = false;")
        h.write_text(s)
        (d/"DIAGNOSTIC_ONLY").write_text("Not a complete attention operator.\n")
        with (d/"compile.log").open("w") as f:
            subprocess.run(["bash",ROOT/"backends/mthreads_s5000/tools/history.sh","build",d],
                           stdout=f,stderr=subprocess.STDOUT,check=True)


def run(hist,out,repeats):
    import torch
    from graph import read, time_graphs
    from runtime import Workspace
    from seal import verify, paths, manifest
    proof=verify(hist)
    data=read()
    tail=paths(hist)[1]
    assert tail.name=="epi14-g1x0"
    meta,launchers,combined={},{},{}
    y=torch.empty_like(data[0].codes,dtype=torch.bfloat16)
    for name,d in (("complete",tail),("affine_off",out/"affine_off"),("tail_only",out/"tail_only")):
        meta[name]=manifest(d)
        assert meta[name]==json.loads((d/"build.json").read_text())
        if d!=tail:
            assert (d/"DIAGNOSTIC_ONLY").is_file()
        ws=Workspace(data,hist/"candidate.so",d/"candidate.so",hist.name,proof["block"],proof["cols"])
        ws.run(y)
        assert torch.isfinite(y).all()
        launchers[name]=lambda ws=ws:ws.launch(1,y)
        # Include the preceding history launch so the state is fresh.
        def pair(ws=ws):
            ws.launch(0,y)
            ws.launch(1,y)
        combined[name]=pair
    result=dict(gpu=os.environ["PV_GPU"],hist=proof["builds"][0],tail=meta,diagnostic_only=True,
                layer=47,context=32768,history_state_bytes=ws.state.numel()*4,
                out_of_context=time_graphs(launchers,repeats,5),
                producer_included=time_graphs(combined,repeats,5))
    for k in ("out_of_context","producer_included"):
        print(k,result[k]["median_ms"],flush=True)
    (out/"tail-ablation.json").write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("build","run"))
    p.add_argument("src",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--repeats",type=int,default=89)
    a=p.parse_args()
    if a.mode=="build":
        build(a.src.resolve(strict=True),a.out.resolve())
    else:
        run(a.src,a.out,a.repeats)
