"""Independently decompose P/V error from an existing policy-29 QA capture.

Only the offline CPU path is used. No engine, driver or XPU is touched.
Each rank checkpoints statistics and validates previously read tensors on
restart. A single durable copy of each observer script goes under run/.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import os
import shutil
import subprocess

from audit_captures import verify_files
from qa_summary import validate, TASKS

HERE=Path(__file__).resolve().parent
HARNESS=HERE.parents[1]/"benchmarks/kunlun_p800/harness"


def main():
    ap=ArgumentParser()
    ap.add_argument("root",type=Path)
    ap.add_argument("--softmax",action="store_true",help="Hold Q/K/V fixed and measure error vs stable FP32 Softmax")
    ap.add_argument("--omit",action="store_true",help="Negative controls on the exact mixed PV windows")
    ap.add_argument("--cast",action="store_true",help="Check FP32 and BF16 P exposure on a 127 capture")
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--workers",type=int,default=4,help="Number of processes per domain")
    ap.add_argument("--parallel",type=int,default=4,help="Maximum concurrent processes in total")
    args=ap.parse_args()
    assert 0<args.workers<=96 and args.parallel>0 and args.threads>0 and __debug__
    root=args.root.resolve(strict=True)
    trial=root/"run"
    assert sum((args.cast,args.omit,args.softmax))<=1
    tag="pv-omit" if args.omit else ("pv-cast2" if args.cast else "pv-components")
    if args.softmax:
        tag="pv-softmax64"
    dest=trial/tag
    dest.mkdir(exist_ok=True)
    assert dest.resolve().parent==trial
    metadata=json.loads((root/"untimed.json").read_bytes())
    validate(trial/"results/spot.json",metadata["binary"],metadata["board"])
    for t in TASKS:
        verify_files(trial,"qa-audit-"+t)
    scripts=[HARNESS/"pv_mixed_reference.py",HERE/"pv_components.py"]
    if args.omit:
        scripts.append(HERE/"pv_omission.py")
    if args.softmax:
        scripts.append(HERE/"pv_softmax.py")
    for script in scripts:
        p=dest/script.name
        if not p.exists():
            shutil.copyfile(script,p)
        assert sha256(p.read_bytes()).digest()==sha256(script.read_bytes()).digest()

    def run(job):
        t,rank=job
        name=f"{t}-{rank}-of-{args.workers}"
        logfile=dest/(name+".log")
        cmd=["bash",str(HERE/"lab.sh"),"cpu",str(trial),tag+"/pv_components.py",
             "--input","qa-audit-"+t,"--run","/probe","--reference",tag+"/pv_mixed_reference.py",
             "--output",tag+"/"+name+".json","--workers",str(args.workers),
             "--rank",str(rank),"--threads",str(args.threads)]
        if args.cast:
            cmd.append("--cast")
        if args.omit:
            cmd.append("--omit")
        if args.softmax:
            cmd.append("--softmax")
        print("Starting",name,flush=True)
        with logfile.open("a") as out:
            subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,check=True,
                           env={**os.environ,"P800_TIMEOUT_SECONDS":os.getenv("P800_TIMEOUT_SECONDS","28800")})
        rows=json.loads((dest/(name+".json")).read_bytes())["rows"]
        assert list(map(int,rows))==list(range(96+rank,192,args.workers))
        print("Done",name,flush=True)
    jobs=[(t,rank) for rank in range(args.workers) for t in sorted(TASKS)]
    with ThreadPoolExecutor(max_workers=args.parallel) as pool:
        list(pool.map(run,jobs))


if __name__=="__main__":
    main()
