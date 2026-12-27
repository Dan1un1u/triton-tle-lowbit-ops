"""Validate the FP16 control and optional FP16 guard. It cannot use affine tail DSOs."""
from pathlib import Path
import json
import sys
from seal import HERE, ORIGINAL, digest, manifest, read


def paths(hist, report):
    if any(f.startswith(("diag","issue","whole")) for f in hist.name.split("-")):
        raise ValueError("Timing probes cannot be deployed")
    tail=report["tail"]
    assert tail in {"fp14-g0x0","fp21-g0x0","fp67-g0x0","fp64-g0x0"}
    return hist,hist.parent/tail


def verify(hist):
    proof=read(hist/"fp.json")
    assert __debug__ and proof["variant"]==hist.name
    assert proof["original"]==[digest(x) for x in ORIGINAL]
    assert proof["builds"]==[manifest(x) for x in paths(hist,proof)]
    assert proof["elements"]==33554432 and 0<=proof["pytorch_l2"]<.01
    assert proof["path"]==digest(HERE/"float_path.py")
    assert proof["stress"]>=32 and proof["cases"]>=6 and proof["algo_l2_max"]<.01
    return proof


def seal(hist,trial,ref):
    d,test=read(trial),read(ref)
    cases=d["cases"]
    assert d["name"]==test["name"]==hist.name
    assert {(r["layer"],r["context"]) for r in cases}>={(23,8192),(23,16384),(23,24576),
                                                          (23,32768),(0,32768),(47,32768)}
    assert all(not r["errors"] and r["checked"]>=32 and 0<=r["algo_l2"]<.01 for r in cases)
    main,=[r for r in cases if r["layer"]==47 and r["context"]==32768]
    assert test["layer"]==47 and test["context"]==32768 and not test["qkv_ready"]
    assert test["output_sha256"]==main["output_sha256"] and test["elements"]==33554432
    assert 0<=test["pytorch_l2"]<.01 and d["path"]==digest(HERE/"float_path.py")
    assert all(r["builds"]==main["builds"] for r in cases)
    assert d["original"]==[digest(x) for x in ORIGINAL]
    assert main["builds"][:2]==[manifest(x) for x in paths(hist,d)]
    proof=dict(variant=hist.name,tail=d["tail"],builds=main["builds"][:2],original=d["original"],
               path=d["path"],elements=test["elements"],pytorch_l2=test["pytorch_l2"],
               algo_l2_max=max(r["algo_l2"] for r in cases),cases=len(cases),
               stress=min(r["checked"] for r in cases),output_sha256=test["output_sha256"],
               graph_ms=main["median_ms"],trial_sha256=digest(trial),cpu_sha256=digest(ref))
    with (hist/"fp.json").open("x") as f:
        json.dump(proof,f,indent=2,allow_nan=False)
    print(verify(hist))


if __name__=="__main__":
    seal(*[Path(x).resolve(strict=True) for x in sys.argv[1:]])
