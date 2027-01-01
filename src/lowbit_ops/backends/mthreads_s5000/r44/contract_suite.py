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
from pv_accuracy import EARLY, GUARDS, window

HERE=Path(__file__).resolve().parent
CONTEXTS=(8192,16384,24576,32768)
LAYERS=(0,23,26,47)


def cases(adaptive=False, all_layers=False, early=False):
    if all_layers:
        assert adaptive
        for layer in range(48):
            for ctx in CONTEXTS:
                low = ctx>8192 and layer not in GUARDS and not (early and ctx==16384 and layer in EARLY)
                yield ctx,layer,("pv" if low else "fp16"),["adaptive"]
        return
    if adaptive:
        # Matched controls plus the active mixed calls at the extended contexts.
        # Include both numerical exceptions in the adaptive dispatch.
        for layer in LAYERS:
            assert layer not in (4,14,45)
            for ctx in CONTEXTS:
                mixed = ctx>8192 and not (early and ctx==16384 and layer in EARLY)
                if mixed:
                    yield ctx,layer,"pv",["adaptive"]
                yield ctx,layer,"fp16",["matched"]+([] if mixed else ["adaptive"])
        return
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


def capture(dst,mixed,fp,adaptive=False,all_layers=False,prefix_budget=False):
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
    if prefix_budget:
        from prefix51 import Budget
        assert adaptive and all_layers
        results["prefix_budget"]=hashlib.sha256((HERE/"prefix51.py").read_bytes()).hexdigest()
    if adaptive:
        results["adaptive"]=True
    if all_layers:
        results["all_layers"]=True
    early = window(low["variant"])
    if early and (not adaptive or prefix_budget):
        raise ValueError("front requires the R44 adaptive contract")
    for ctx,layer,kind,arms in cases(adaptive,all_layers,early):
        task=item(ctx,layer,kind,arms)
        folder=dst/task["key"]
        folder.mkdir(mode=0o700)
        source=read(ctx,layer)
        paths=[d/"candidate.so" for d in roots[kind]]
        recipe=proof[kind]["variant"]
        out=torch.empty_like(source[0].codes,dtype=torch.bfloat16)
        assert out.shape==(8192,32,128)
        delayed = early and ctx==16384 and layer in EARLY
        if kind=="pv" or delayed:
            impl=Workspace
            if adaptive:
                from v_policy import ZeroCenter,WIDE
                from headroom import Scaled
                impl=ZeroCenter if layer==0 else Scaled if layer in WIDE else Workspace
            if prefix_budget:
                impl=Budget
            history, tail = (d/"candidate.so" for d in roots["pv"])
            ws=impl(source,history,tail,low["variant"],low["block"],low["cols"])
            if prefix_budget:
                ws.zero=(layer==0)
            elif adaptive and layer in WIDE:
                ws.factor=16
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
        if kind=="fp16":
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
    assert len(results["cases"])==(192 if all_layers else 27 if early else 28 if adaptive else 22)
    save(dst/"capture.json",results)


def validate(result):
    a=result.get("adaptive",False)
    budget=result.get("prefix_budget")
    if budget:
        assert a and result["all_layers"]
        assert budget==hashlib.sha256((HERE/"prefix51.py").read_bytes()).hexdigest()
    all_layers=result.get("all_layers",False)
    early = window(result["proof"]["pv"]["variant"])
    if early:
        assert a and not budget
    spec=[item(*args) for args in cases(a,all_layers,early)]
    assert len(result["cases"])==len(spec)==(192 if all_layers else 27 if early else 28 if a else 22)
    for expected,row in zip(spec,result["cases"]):
        assert all(row[k]==v for k,v in expected.items())
        assert row["name"]==result["proof"][row["kind"]]["variant"]
        assert row["metadata_reused"]==(row["kind"]=="pv" and row["context"]>16384)
        assert row["replays"]==6
        ref=row["reference"]
        assert all(ref[k]==row[k] for k in ("name","layer","context","output_sha256"))
        low=a and row["kind"]=="pv"
        assert ref.get("zero_center",False)==(low and row["layer"]==0)
        assert ref.get("prefix_budget",False)==bool(low and budget)
        assert ref.get("v_factor",1)==(16 if low and not budget and row["layer"] in (22,23,24,25) else 1)
        assert ref["elements"]==33554432 and not ref["qkv_ready"] and not ref["projected"]
        assert 0<=ref["pytorch_l2"]<.01 and len(ref["by_head_cumulative"])==32
        last=ref["by_head_cumulative"][-1]
        assert abs((last["err2"]/last["norm2"])**.5-ref["pytorch_l2"])<1e-12
    expected_layers=range(48) if all_layers else LAYERS
    for arm in (("adaptive",) if all_layers else ("matched","adaptive") if a else ("matched","pv","guarded")):
        selected=[z for z in result["cases"] if arm in z["policies"]]
        assert sorted((z["layer"],z["context"]) for z in selected)==[(l,c) for l in expected_layers for c in CONTEXTS]
    return max(r["reference"]["pytorch_l2"] for r in result["cases"])


def cpu(dst,stripe=None,merge=False):
    doc=json.loads((dst/"capture.json").read_bytes())
    def check(row):
        folder=dst/row["key"]
        args=[sys.executable,"-B",str(HERE/"reference.py"),str(folder),row["name"],
            "--layer",str(row["layer"]),"--context",str(row["context"]),"--threads","3"]
        if doc.get("adaptive") and row["kind"]=="pv":
            if row["layer"]==0:
                args+=["--zero-center"]
            if doc.get("prefix_budget"):
                args+=["--prefix-budget"]
            elif row["layer"] in (22,23,24,25):
                args+=["--v-factor","16"]
        if not merge:
            with (folder/"cpu.log").open("w") as stream:
                subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,check=True)
        ref=json.loads((folder/(row["name"]+".32heads.json")).read_bytes())
        assert ref["output_sha256"]==row["output_sha256"]
        row["reference"]=ref
        print(row["key"],ref["pytorch_l2"],flush=True)
    # Keep the pair of processes inside the CPU-only container's six-core budget.
    with ThreadPoolExecutor(max_workers=2) as workers:
        if stripe is None:
            group=doc["cases"]
        else:
            assert not merge and doc["all_layers"]
            group=[r for r in doc["cases"] if r["layer"]%4==stripe]
            assert len(group)==48
        list(workers.map(check,group))
    if stripe is not None:
        return
    print("highest",validate(doc),flush=True)
    save(dst/"reference-suite.json",doc)


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["capture","cpu","verify"])
    p.add_argument("dest",type=Path)
    p.add_argument("--pv",type=Path)
    p.add_argument("--fp",type=Path)
    p.add_argument("--adaptive",action="store_true",help="Capture 28 cases for the three-guard V policy")
    p.add_argument("--prefix-budget",action="store_true",help="All-layer check for the R51 prefix range rule")
    p.add_argument("--all-layers",action="store_true",help="Check the route actually selected for all 48 x 4 blocks")
    p.add_argument("--stripe",type=int,choices=range(4),help="CPU-only subset of all-layer reference")
    p.add_argument("--merge",action="store_true",help="Validate four completed CPU subsets in place")
    a=p.parse_args()
    assert not a.all_layers or (a.mode=="capture" and a.adaptive)
    assert (a.stripe is None and not a.merge) or a.mode=="cpu"
    if a.mode=="capture":
        capture(a.dest,a.pv,a.fp,a.adaptive,a.all_layers,a.prefix_budget)
    elif a.mode=="cpu":
        cpu(a.dest,a.stripe,a.merge)
    else:
        print(validate(json.loads(a.dest.read_bytes())))
