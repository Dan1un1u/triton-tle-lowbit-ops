"""Use the locked runtime and mount an evaluation set in a disposable container."""
import argparse
from pathlib import Path
import os
import re
import subprocess
import sys
import importlib.util

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backends/mthreads_s5000"
spec = importlib.util.spec_from_file_location("handoff", BACKEND/"tools/replay-8k.py")
handoff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(handoff)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("gpu", choices="01234567")
    p.add_argument("arm", choices=("bf16","w8a8","native","adapter","compat-int8"))
    p.add_argument("inputs", type=Path)
    args, extra = p.parse_known_args()
    assert __debug__ and re.fullmatch(r"[a-z0-9][a-z0-9-]{1,39}",args.name)
    lock = handoff.LOCK
    root = Path(os.environ.get("FLAGOS_S5000_ROOT",lock["server"]["root"]))
    overlay = root / lock["server"]["frozen_runtime"] / "overlay"
    handoff.verify_runtime(root,overlay)
    cfg = lock["runs"]["w8a8" if args.arm=="w8a8" else "bf16"]
    arm = {"native":"w8a8","adapter":"vendor-w8a8","compat-int8":"vendor-w8a8"}.get(args.arm,cfg["arm"])
    env = {k:v for k,v in os.environ.items() if not k.startswith("FLAGOS_")}
    env.update(FLAGOS_S5000_ROOT=str(root), FLAGOS_S5000_IMAGE=lock["image"]["id"],
               FLAGOS_S5000_OFFICIAL_IMAGE="1", FLAGOS_S5000_OVERLAY=str(overlay),
               PV_TASKS=str(args.inputs.resolve(strict=True)), **cfg.get("env",{}))
    mounts = '--mount "type=bind,src=$PV_TASKS,dst=/tasks,readonly"'
    if args.arm=="compat-int8":
        # Explicitly separate from the stock 'native' launch and the older adapter.
        assert not os.environ.get("S5000_ATTENTION_FROM")
        mounts+=' --ulimit core=0:0 -e PYTHONPATH=/flagtree:/flagos-src'
        mounts+=' --mount "type=bind,src=$FLAGOS_S5000_OVERLAY,dst=/flagtree,readonly"'
        env["DISPATCH85"]=str(Path(__file__).with_name("dispatch85.py").resolve(strict=True))
        mounts+=' --mount "type=bind,src=$DISPATCH85,dst=/flagos-src/backends/mthreads_s5000/vendor_int8_runtime.py,readonly"'
    if os.environ.get("S5000_ATTENTION_FROM"):
        import seal
        assert args.arm=="w8a8"
        history = Path(os.environ["S5000_ATTENTION_FROM"]).resolve(strict=True)
        history_proof=seal.verify(history)
        _,tail = seal.paths(history)
        env.update(FLAGOS_S5000_TESTED_LIBRARY=str(history/"candidate.so"),
                   PV_PROOF=str(history/"attention.json"),PV_TAIL=str(tail/"candidate.so"))
        mounts += ' --mount "type=bind,src=$PV_PROOF,dst=/pv-proof.json,readonly"'
        mounts += ' --mount "type=bind,src=$PV_TAIL,dst=/pv-tail.so,readonly"'
    if os.environ.get("S5000_GUARD_FROM"):
        import fp_seal
        assert args.arm=="w8a8"
        if not os.environ.get("S5000_ATTENTION_FROM"):
            assert "--matched-only" in extra and os.environ.get("S5000_WRITER_FROM")
        fp=Path(os.environ["S5000_GUARD_FROM"]).resolve(strict=True)
        report=fp_seal.verify(fp)
        _,fp_tail=fp_seal.paths(fp,report)
        env.update(FP_HISTORY=str(fp/"candidate.so"),FP_TAIL=str(fp_tail/"candidate.so"),
                   FP_PROOF=str(fp/"fp.json"))
        for key,dest in (("FP_HISTORY","/guard-h.so"),("FP_TAIL","/guard-t.so"),("FP_PROOF","/guard-proof.json")):
            mounts+=' --mount "type=bind,src=$'+key+',dst='+dest+',readonly"'
    if os.environ.get("S5000_WRITER_FROM"):
        import ingress_seal
        assert args.arm=="w8a8" and os.environ.get("S5000_GUARD_FROM")
        writer=Path(os.environ["S5000_WRITER_FROM"]).resolve(strict=True)
        ingress_seal.proof(writer)
        env.update(WT_SO=str(writer/"writer.so"),WT_PROOF=str(writer/"writer.json"))
        mounts+=' --mount "type=bind,src=$WT_SO,dst=/ingress.so,readonly"'
        mounts+=' --mount "type=bind,src=$WT_PROOF,dst=/ingress-proof.json,readonly"'
    if os.environ.get("S5000_PREVIOUS_FROM"):
        assert args.arm=="w8a8" and os.environ.get("S5000_GUARD_FROM") and "--crossover" in extra
        prev=Path(os.environ["S5000_PREVIOUS_FROM"]).resolve(strict=True)
        guard=Path(os.environ["S5000_PREVIOUS_GUARD"]).resolve(strict=True)
        seal.verify(prev)
        _,pt=seal.paths(prev)
        _,gt=fp_seal.paths(guard,fp_seal.verify(guard))
        for i,(src,dst) in enumerate(((prev/"attention.json","pv-proof.json"),
                                     (prev/"candidate.so","tested-history.so"),(pt/"candidate.so","pv-tail.so"),
                                     (guard/"fp.json","guard-proof.json"),(guard/"candidate.so","guard-h.so"),
                                     (gt/"candidate.so","guard-t.so"))):
            env["PV_OLD_"+str(i)]=str(src)
            mounts+=' --mount "type=bind,src=$PV_OLD_'+str(i)+',dst=/previous-'+dst+',readonly"'
    if "--prefix-budget" in extra or "--joint-scan" in extra:
        from prefix_cpu51 import evidence
        import json
        if "--joint-scan" in extra:
            assert "--layer-audit" in extra and "--prefix-budget" not in extra
            assert args.arm=="w8a8" and os.environ.get("S5000_WRITER_FROM")
        elif "--retrieval-r51-only" in extra:
            assert args.arm=="w8a8" and os.environ.get("S5000_WRITER_FROM")
            assert not os.environ.get("S5000_PREVIOUS_FROM")
            assert "--same-writer" not in extra and "--crossover" not in extra
        else:
            assert "--same-writer" in extra and os.path.samefile(prev,history)
            assert os.path.samefile(guard,fp)
        folder=Path(os.environ["S5000_PREFIX_CHECK"]).resolve(strict=True)
        proof=evidence(folder,history_proof)
        dest=folder/(args.name+"-budget.json")
        with dest.open("x") as f:
            json.dump(proof,f,allow_nan=False)
        env["BUDGET_FILE"]=str(dest)
        mounts+=' --mount "type=bind,src=$BUDGET_FILE,dst=/budget-proof.json,readonly"'
    script = (BACKEND/"run-32k.sh").read_text()
    script, n = re.subn("^source_dir=.*$", 'source_dir="$PWD"', script, flags=re.MULTILINE)
    assert n == 1 and script.count("runtime_mounts=()") == 1
    script = script.replace("runtime_mounts=()", "runtime_mounts=("+mounts+")")
    assert script.count("-m backends.mthreads_s5000.bench_32k")==1
    script = script.replace("-m backends.mthreads_s5000.bench_32k", "-m research.s5000_pv.natural")
    command = ["bash", "-c", script, "run-32k.sh", arm, args.name, args.gpu, *extra]
    if "--step-audit" in extra:
        from monitor55 import observe
        return observe(args.name,args.gpu,command,REPO,env)
    return subprocess.run(command, cwd=REPO, env=env).returncode


if __name__=="__main__":
    sys.exit(main())
