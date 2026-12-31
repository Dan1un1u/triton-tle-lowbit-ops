"""Require an exact match between the tail just tested and the model's two DSOs."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
BACKEND = HERE.parents[1]/"backends/mthreads_s5000"
sys.path.insert(0,str(BACKEND/"tools"))
from history_build import digest, manifest

ORIGINAL = [BACKEND/("w8a8-prefill-"+name+".so") for name in ("history-cached-anchor","tail-shared-boundary")]


def paths(hist, tail_id=None):
    name = hist.name
    flags = name.split("-")
    if any(f.startswith(("diag","whole","issue")) for f in flags) or "prefence" in flags or "interleave" in flags:
        raise ValueError("Counterfactual probes are not deployable")
    assert "epi" in flags and not set(flags)&{"implicit","fixed","bare","clock","jointclock","nocorr","nopack"}
    guard, = [f for f in flags if f.startswith("g") and "x" in f]
    if set(flags)&{"early","v1","h160","h320","eagerks","hm","stream","nosync","p128","readcache","readmem","h384","h576","h768","h192","h256",
                   "interleave","short2","short4","short8","wide2","wide8","p4","cta1","cta2","cta3"}:
        raise ValueError("This scheduling or layout experiment is not eligible for deployment")
    closed=bool(set(flags)&{"join","joint","joinv","waitq","separate"})
    if tail_id is None:
        tail_id=read(hist/"attention.json").get("tail_id","epi")
    assert tail_id in (("epi11","epi14","epi15","epi16","epi19","epi20","epi21","epi22","epi23","epi64","epi67") if closed else ("epi",))
    if tail_id in ("epi64","epi67"):
        assert guard=="g1x0" and "denseflags" in flags and flags[0]=="e4"
    return [hist,hist.parent/(tail_id+"-"+guard)]


def read(path):
    return json.loads(path.read_text())


def verify(hist):
    report = read(hist/"attention.json")
    if not __debug__:
        raise ValueError("Verification requires asserts")
    assert report["variant"] == hist.name
    assert report["original"] == [digest(x) for x in ORIGINAL]
    assert report["builds"] == [manifest(x) for x in paths(hist)]
    assert report["elements"]==33554432 and 0<=report["pytorch_l2"]<.01
    assert report["runtime"] == digest(HERE/"runtime.py")
    assert report["graph_ms"]["candidate"]>0 and report["graph_ms"]["control"]>0
    return report


def seal(hist, trial, cpu):
    record, ref = read(trial),read(cpu)
    name = hist.name
    item = record["details"][name]
    assert ref["name"] == name and ref["context"] == record["context"] == 32768
    assert ref["layer"] == record["layer"] == 47 and ref["elements"]==33554432
    assert ref["output_sha256"] == item["output_sha256"]
    assert 0<=ref["pytorch_l2"]<.01 and item["stable"] and item["replay_verified"]
    assert item["stage"]["code_mismatch"]<.00002 and item["stress"]>=10
    if "vendor" in name.split("-"):
        sibling = name.replace("-vendor-", "-")
        assert record["details"][sibling]["output_sha256"]==item["output_sha256"]
    assert record["details"]["frozen"]==[digest(x) for x in ORIGINAL]
    assert record["runtime"]==digest(HERE/"runtime.py")
    tail_id=record.get("tail_id","epi")
    dirs=paths(hist,tail_id)
    assert [manifest(x) for x in dirs] == item["builds"]
    for p in dirs:
        assert manifest(p)==read(p/"build.json")
    report = dict(variant=name,tail_id=tail_id,builds=item["builds"],original=record["details"]["frozen"],
                  runtime=record["runtime"],gpu=record["gpu"],block=record["block"],cols=record["cols"],
                  graph_ms=dict(control=record["median_ms"]["frozen"],candidate=record["median_ms"][name]),
                  pytorch_l2=ref["pytorch_l2"],algo_l2=item["algo_l2"],elements=ref["elements"],
                  output_sha256=ref["output_sha256"],trial_sha256=digest(trial),cpu_sha256=digest(cpu))
    with (hist/"attention.json").open("x") as fp:
        json.dump(report, fp, indent=2,allow_nan=False)
    print(verify(hist))


if __name__=="__main__":
    seal(*[Path(f).resolve(strict=True) for f in sys.argv[1:]])
