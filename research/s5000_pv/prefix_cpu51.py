"""Verify causal one-bit range selection on independent PyTorch outputs."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def validate(doc,measured):
    assert len(doc)==15
    assert {(row["layer"],row["context"]) for row in doc}=={
        (layer,ctx) for layer in (0,16,23,26,47) for ctx in (16384,24576,32768)}
    for row in doc:
        case,=[r for r in measured["cases"] if (r["layer"],r["context"])==(row["layer"],row["context"])]
        assert row["elements"]==33554432 and row["name"]==measured["variant"]
        assert row["output_sha256"]==case["arms"]["bit1"]["digest"]
        assert bool(row.get("zero_center"))==(row["layer"]==0)
        assert row["prefix_budget"] and 0<=row["pytorch_l2"]<.01
    return max(row["pytorch_l2"] for row in doc)


def evidence(folder,primary):
    """Validate the test record before mounting only its summary in vLLM."""
    cpu=folder/"cpu.json"
    measured=folder/"pairs.json"
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    record=json.loads(measured.read_bytes())
    loss=validate(json.loads(cpu.read_bytes()),record)
    assert record["diagnostic"]==sha(Path(__file__).with_name("prefix51.py"))
    assert record["variant"]==primary["variant"] and len(record["cases"])==135
    assert {(r["layer"],r["context"]) for r in record["cases"]}=={
        (i,c) for i in range(48) if i not in (4,14,45) for c in (16384,24576,32768)}
    identity=[x["candidate.so"] for x in primary["builds"]]
    for r in record["cases"]:
        assert r["arms"]["r44"]["hashes"]==r["arms"]["bit1"]["hashes"]==identity
        assert r["arms"]["bit1"]["max_in_prefix"]<=224.01
    return dict(cpu=sha(cpu),gpu=sha(measured),calibrator=record["diagnostic"],fp8=identity,
                maximum=loss,contexts=135,pytorch_contexts=15)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    record=json.loads((a.folder/"pairs.json").read_bytes())
    name=record["variant"]
    def one(row):
        layer,ctx=row["layer"],row["context"]
        folder=a.folder/f"{layer}-{ctx}"
        cmd=[sys.executable,"-B",str(Path(__file__).with_name("reference.py")),str(folder),name,
             "--context",str(ctx),"--layer",str(layer),"--threads","3","--prefix-budget"]
        if layer==0:
            cmd.append("--zero-center")
        with (folder/"cpu.log").open("w") as log:
            subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
        result=json.loads((folder/(name+".32heads.json")).read_bytes())
        print(layer,ctx,result["pytorch_l2"],flush=True)
        return result
    with ThreadPoolExecutor(2) as pool:
        doc=list(pool.map(one,[r for r in record["cases"] if "timing" in r]))
    print("max",validate(doc,record))
    with (a.folder/"cpu.json").open("x") as f:
        json.dump(doc,f,allow_nan=False)
