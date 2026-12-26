"""Graph timer for the exact binaries used by traffic_layers, without tracing."""
from hashlib import sha256
import json
import os
from pathlib import Path
import torch
import release_test as core


def long_pairs(arms):
    groups=[]
    for block in range(8):
        order=["pinned","packed"] if block%4 in (0,3) else ["packed","pinned"]
        groups.append(core_time({name:arms[name] for name in order}))
    from statistics import median
    return {name:dict(ms=median(z[name]["ms"] for z in groups),sets=[z[name] for z in groups])
            for name in arms}


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    args=p.parse_args()
    assert os.environ.get("XPU_ENABLE_PROFILER_TRACING")=="0"
    ref=json.loads(Path("traffic_layers.json").read_text())
    board=sha256(os.environ["P800_EXPECTED_UUID"].encode()).hexdigest()[:12]
    assert board==ref["board"]
    core.setup()
    core.full.DIRECT_NORMALIZE_MODE="direct"
    os.environ["FLAGOS_P800_PREFILL_CALIBRATION_PIPELINE"]="1"
    ops={n:core.SdnnKernel(core.STEM,Path("arms",n+".xpubin")) for n in ("pinned","packed")}
    assert ref["binaries"]=={k:sha256(v.blob).hexdigest() for k,v in ops.items()}
    assert len({op.function.value for op in ops.values()})==2
    core_time=core.measure
    core.measure=long_pairs
    report=dict(board=board,binaries=ref["binaries"],tracing=False,rows={})
    with torch.cuda.stream(torch.cuda.Stream()):
        for key,info in ref["rows"].items():
            rec=core.check(int(key),args.input/f"tail-layer-{key}.pt",ops)
            for name in ("control","repairs","preconverted","exact_before_after"):
                assert rec[name]==info[name]
            report["rows"][key]=rec
            Path("quiet.json").write_text(json.dumps(report,allow_nan=False))
