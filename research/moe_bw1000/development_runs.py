"""Recreate the M243, M251 and M258 development contrasts without accessing a holdout.

Each invocation runs just one named stage. No worker, device or output directory
is selected implicitly. Use --print-only to inspect the launch plan on a CPU.
"""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

from moe_runs import LAB, artifact, commands

TRIALS=("projection","capacity","stores")


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("trial",choices=TRIALS)
    p.add_argument("action",choices=("capture","proof","measure","collect"))
    for key in ("workspace","ref-src","reference","cases"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--prefix",required=True)
    p.add_argument("--gpu",required=True)
    p.add_argument("--inputs",type=Path,help="Prior checked S296 capture, on this GPU only")
    p.add_argument("--fixed-budget",choices=("joint4","norm4","norm4-code3"),
                   help="Use the same residency limit at both endpoints of the store crossover")
    p.add_argument("--capacity-control",choices=("M235","gate","down","M243"),
                   help="Which of the four projection arms to keep during the capacity study")
    p.add_argument("--print-only",action="store_true")
    a=p.parse_args(argv)
    if not a.prefix or len(a.prefix)>40 or a.prefix=="ref":
        p.error("use a private, non-reference run prefix of 1 to 40 characters")
    if a.action=="capture" and a.inputs is not None:
        p.error("omit --inputs when creating a new capture")
    if a.trial!="capacity" and a.capacity_control:
        p.error("only the capacity grid accepts a projection control")
    if a.trial!="stores" and a.fixed_budget:
        p.error("only the store grid accepts a fixed resource constraint")
    return a


def plan(a):
    root=a.workspace.resolve()
    def job(suffix):
        return root/"jobs"/artifact(a,suffix).name
    def tool(script,*args):
        return [sys.executable,"-B",str(LAB/script),*map(str,args)]
    def invoke(key,*args):
        return tool("launch.py","--ref-src",a.ref_src.resolve(),"--root",a.reference.resolve(),
                    "--gpu",a.gpu,"--cases",a.cases.resolve(),"--out",job(key),*args)
    capacity=a.trial=="capacity"
    source=a.capacity_control or "M243"
    gate="both4" if source in ("M243","gate") else "publish8"
    down="only64" if source in ("M243","down") else "offset5"
    stores=a.trial=="stores"
    if stores:gate=down="write_s"
    gate0,down0=("both4","only64") if stores else ("publish8","offset5")
    budget="norm4-code3" if capacity else a.fixed_budget
    base={**vars(a),"candidate":"p_duet","tail":164,"panel":None,
          "encode_schedule":"guarded","gate_schedule":gate,"down_schedule":down,
          "wave_budget":budget}
    if a.action=="capture":
        yield from commands(argparse.Namespace(**base,stage="capture"))
        return
    if a.action=="proof":
        def rounds(command,count):
            command[command.index("--rounds")+1]=str(count)
            return command
        if not capacity:
            control=dict(base,gate_schedule=gate0 if stores else None,down_schedule=down0)
            first=next(commands(argparse.Namespace(**control,stage="proof")))
            first[first.index("--out")+1]=str(job("base"))
            yield rounds(first,23)
        for cmd,n in zip(commands(argparse.Namespace(**base,stage="proof")),(23,57,56),strict=True):
            yield rounds(cmd,n)
        return
    first="op" if capacity else "base"
    if a.action=="measure":
        if not a.print_only:
            from ffn_issue_live import identity
            from ffn_budget import lab_request
            from ffn_encoder_live import validate
            for key,g,d,w in ([("op",gate,down,budget)]+([] if capacity else
                              [("base",gate0,down0,budget)])):
                x=json.loads((job(key)/"ffn-lab.json").read_bytes())
                assert x["verified"] and x["down_issue"]["key"]==d and identity(x["gate_issue"])==g
                validate(x)
                assert (lab_request(x) or {}).get("policy")==w
        experiment=("--budget-grid",) if capacity else ("--schedule-control",job("op"))
        yield invoke("","--arms","s296","p_duet+cross","--decode-pair","rgt",
                     "--op-proof",job(first),"--decode-proof",job("dec"),
                     "--compact-proof",job("co"),"--packed-decode",164,"--telemetry",
                     *experiment,"--audit-dev","--limit",16,"natural")
        return
    assert a.action=="collect"
    # Work from receipts only. Never rerun an experiment for an export failure.
    other=[] if capacity else [job("op")]
    yield tool("grid_review.py",job(""),job(first),*other,artifact(a,".json"))
    yield tool("tally.py",job(""),artifact(a,"nat.json"))


def main():
    a=parse()
    if not __debug__:raise RuntimeError("runtime checks must remain enabled")
    jobs=list(plan(a))
    if not a.print_only:
        root=a.workspace.resolve(strict=True)
        if not root.is_dir() or root.stat().st_mode&0o077:
            raise ValueError("workspace must be a private directory")
        if not (root/"jobs").is_dir():
            raise ValueError("prepare the S296 control first")
        # Refuse even a partially used prefix before launching any expensive job.
        for c in jobs:
            path=Path(c[c.index("--out")+1] if "--out" in c else c[-1])
            if path.exists():raise FileExistsError(path)
    for cmd in jobs:
        print(shlex.join(cmd),flush=True)
        if not a.print_only:subprocess.run(cmd,check=True)


if __name__=="__main__":main()
