"""Independent full post-RoPE PyTorch references for the common operator input."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from contract_suite import cases,item,save

HERE=Path(__file__).resolve().parent


def check_task(row,arm,ref):
    name=row["name"]
    assert ref["name"]==name and ref["layer"]==row["layer"] and ref["context"]==row["context"]
    assert ref["qkv_ready"] and ref["projected"]
    assert ref["output_sha256"]==row["post"][arm]
    assert ref["elements"]==33554432 and 0<=ref["pytorch_l2"]<.01
    assert bool(ref.get("prefix_budget"))==(arm=="r51")
    assert bool(ref.get("zero_center"))==(row["layer"]==0 and arm!="matched")
    assert ref.get("v_factor",1)==(16 if row["layer"] in (22,23,24,25) and arm=="r44" else 1)
    assert len(ref["by_head_cumulative"])==32
    last=ref["by_head_cumulative"][-1]
    assert abs((last["err2"]/last["norm2"])**.5-ref["pytorch_l2"])<1.e-12


def crosscheck(full,post):
    expected=[item(*args) for args in cases(True,True)]
    assert len(expected)==len(post["cases"])==len(full["cases"])==192
    for s,p,f in zip(expected,post["cases"],full["cases"],strict=True):
        assert all(p[k]==v==f[k] for k,v in s.items())
        assert p["writer_exact"] and p["name"]==f["name"]==post["proof"][s["kind"]]["variant"]
        assert set(p["post"])==set(p["production"])==set(f["reference"])
        assert set(p["post"])==({"r44","r51"} if p["kind"]=="pv" else {"matched"})
        for name,t in f["reference"].items():
            check_task(p,name,t)
    return max(t["pytorch_l2"] for f in full["cases"] for t in f["reference"].values())


def run(folder,stripe,merge):
    post=json.loads((folder/"capture.json").read_bytes())
    def execute(pair):
        row,arm=pair
        base=folder/row["key"]/arm
        args=[sys.executable,"-B",str(HERE/"reference.py"),str(base),row["name"],"--qkv","--projected",
              "--layer",str(row["layer"]),"--context",str(row["context"]),"--threads","3"]
        if arm!="matched" and row["layer"]==0:
            args.append("--zero-center")
        if arm=="r51":
            args.append("--prefix-budget")
        if arm=="r44" and row["layer"] in (22,23,24,25):
            args.extend(["--v-factor","16"])
        output=base/(row["name"]+".32heads.json")
        if not merge and not output.exists():
            with (base/"cpu.log").open("w") as f:
                subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
        ref=json.loads(output.read_bytes())
        check_task(row,arm,ref)
        print(row["key"],arm,ref["pytorch_l2"],flush=True)
        return ref
    assert stripe is None or not merge
    jobs=[(r,arm) for r in post["cases"] if stripe is None or r["layer"]%4==stripe for arm in r["post"]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        refs=list(pool.map(execute,jobs))
    if stripe is not None:
        return
    assert len(refs)==327
    docs=[{**item(*s),"name":row["name"],"reference":{}} for s,row in zip(cases(True,True),post["cases"],strict=True)]
    for (row,arm),ref in zip(jobs,refs,strict=True):
        i=row["layer"]*4+row["context"]//8192-1
        docs[i]["reference"][arm]=ref
    full=dict(cases=docs)
    print("Highest",crosscheck(full,post))
    save(folder/"post-reference.json",full)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires Python assertions")
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--stripe",type=int,choices=range(4))
    p.add_argument("--merge",action="store_true")
    a=p.parse_args()
    run(a.folder,a.stripe,a.merge)
