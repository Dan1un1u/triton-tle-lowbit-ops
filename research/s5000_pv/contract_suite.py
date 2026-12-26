"""Full-output, per-case reference checks across first, middle, and final chunks.

Only compact metadata leaves the private scratch area. GPU and CPU phases
are separate so that the CPU phase does not hold the accelerator.
"""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from protection import select

HERE=Path(__file__).resolve().parent
CONTEXTS=(8192,16384,24576,32768)
LAYERS=(0,23,26,47)


def cases():
    policy=select(json.loads((HERE/"evidence"/"mdl17-scan.json").read_bytes()))
    for layer in LAYERS:
        for ctx in CONTEXTS:
            low=ctx>8192 and layer not in policy["base"]
            if low:
                yield ctx,layer,"pv",(["pv","guarded"] if layer not in policy["protected"] else ["pv"])
            yield ctx,layer,"fp16",["matched"]+[
                tag for tag,mask in (("pv","base"),("guarded","protected"))
                if ctx==8192 or layer in policy[mask]]


def save(fn,doc):
    fn.write_bytes((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())


def item(ctx,layer,kind,arms):
    return dict(key=f"L{layer}-{ctx}-{kind}",context=ctx,layer=layer,kind=kind,policies=arms)


def capture(dst,mixed,fp):
    import torch
    from graph import read,capture_graph
    from runtime import Workspace
    from float_path import FloatWorkspace
    import seal,fp_seal

    low,full=seal.verify(mixed),fp_seal.verify(fp)
    roots={"pv":seal.paths(mixed),"fp16":fp_seal.paths(fp,full)}
    proof={"pv":low,"fp16":full}
    seen={}
    dst.mkdir(mode=0o700)
    results=dict(gpu=os.environ["PV_GPU"],proof=proof,cases=[])
    for ctx,layer,kind,arms in cases():
        task=item(ctx,layer,kind,arms)
        folder=dst/task["key"]
        folder.mkdir(mode=0o700)
        source=read(ctx,layer)
        paths=[d/"candidate.so" for d in roots[kind]]
        recipe=proof[kind]["variant"]
        out=torch.empty_like(source[0].codes,dtype=torch.bfloat16)
        assert out.shape==(8192,32,128)
        if kind=="pv":
            ws=Workspace(source,*paths,recipe,low["block"],low["cols"])
            if ctx==16384:
                prior=None
                ws.calibrate()
                seen[layer]=ws.meta.clone()
            else:
                prior=seen[layer]
                ws.calibrate()
                assert torch.equal(ws.meta,prior)
            def op():
                return ws.run(out,prior)
        else:
            ws=FloatWorkspace(source,*paths)
            def op():
                return ws.run(out)
        expected=op().clone()
        assert torch.isfinite(expected).all()
        g,y=capture_graph(torch.musa,op)
        for _ in range(6):
            ws.state.fill_(float("nan"))
            y.fill_(float("nan"))
            g.replay()
            assert torch.equal(y,expected)
        actual=expected.cpu().contiguous()
        task.update(name=recipe,replays=6,metadata_reused=kind=="pv" and ctx>16384,
                    output_sha256=hashlib.sha256(actual.view(torch.uint8).numpy()).hexdigest())
        torch.save(actual,folder/(recipe+".pt"))
        results["cases"].append(task)
        print(task["key"],"graph verified",flush=True)
        del g,ws,y,expected,actual,source,out,op
    assert len(results["cases"])==22
    save(dst/"capture.json",results)


def validate(result):
    spec=[item(*args) for args in cases()]
    assert len(result["cases"])==len(spec)==22
    for expected,row in zip(spec,result["cases"]):
        assert all(row[k]==v for k,v in expected.items())
        assert row["name"]==result["proof"][row["kind"]]["variant"]
        assert row["metadata_reused"]==(row["kind"]=="pv" and row["context"]>16384)
        assert row["replays"]==6
        ref=row["reference"]
        assert all(ref[k]==row[k] for k in ("name","layer","context","output_sha256"))
        assert ref["elements"]==33554432 and not ref["qkv_ready"] and not ref["projected"]
        assert 0<=ref["pytorch_l2"]<.01 and len(ref["by_head_cumulative"])==32
        last=ref["by_head_cumulative"][-1]
        assert abs((last["err2"]/last["norm2"])**.5-ref["pytorch_l2"])<1e-12
    for arm in ("matched","pv","guarded"):
        selected=[z for z in result["cases"] if arm in z["policies"]]
        assert sorted((z["layer"],z["context"]) for z in selected)==[(l,c) for l in LAYERS for c in CONTEXTS]
    return max(r["reference"]["pytorch_l2"] for r in result["cases"])


def cpu(dst):
    doc=json.loads((dst/"capture.json").read_bytes())
    def check(row):
        folder=dst/row["key"]
        args=[sys.executable,"-B",str(HERE/"reference.py"),str(folder),row["name"],
            "--layer",str(row["layer"]),"--context",str(row["context"]),"--threads","3"]
        with (folder/"cpu.log").open("w") as stream:
            subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=True)
        ref=json.loads((folder/(row["name"]+".32heads.json")).read_bytes())
        assert ref["output_sha256"]==row["output_sha256"]
        row["reference"]=ref
        print(row["key"],ref["pytorch_l2"],flush=True)
    # Keep the pair of processes inside the CPU-only container's six-core budget.
    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(check,doc["cases"]))
    print("highest",validate(doc),flush=True)
    save(dst/"reference-suite.json",doc)


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["capture","cpu","verify"])
    p.add_argument("dest",type=Path)
    p.add_argument("--pv",type=Path)
    p.add_argument("--fp",type=Path)
    a=p.parse_args()
    if a.mode=="capture":
        capture(a.dest,a.pv,a.fp)
    elif a.mode=="cpu":
        cpu(a.dest)
    else:
        print(validate(json.loads(a.dest.read_bytes())))
