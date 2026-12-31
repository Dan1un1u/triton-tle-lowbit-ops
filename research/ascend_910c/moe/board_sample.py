"""Passive, optional host-side sampling of selected board contention during one run.

Usage: python3 -B board_sample.py LOG RC BOARD > observation.json
LOG and RC are the caller's private staging log and completion marker.
Never acquires, locks, kills or changes a device. No PIDs/command lines in output.
The host and the kernel are allowed to run processes between samples.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import subprocess
import time


def count(report, cid, proc=Path("/proc")):
    pids=set(re.findall(r"Process id:\s*(\d+)",report))
    if not pids and "No process in device." not in report:
        return [0,0,1]
    own=other=unknown=0
    for pid in pids:
        try:
            group=(proc/pid/"cgroup").read_text()
        except OSError:
            unknown+=1
            continue
        if cid in group:
            own+=1
        elif re.search(r"[a-f0-9]{64}",group):
            other+=1
        else:
            unknown+=1
    return [own,other,unknown]


def sample(board,die,cid):
    try:
        line=subprocess.check_output(["npu-smi","info","-t","proc-mem","-i",str(board),"-c",str(die)],
                                     text=True,stderr=subprocess.DEVNULL,timeout=8)
    except (OSError,subprocess.SubprocessError):
        return [0,0,1]
    return count(line,cid)


def locate(log):
    if not log.is_file():
        return
    stage=next((x[7:].strip() for x in log.read_text(errors="replace").splitlines()
                if x.startswith("STAGED ")),None)
    if not stage:
        return
    for tail in ("c8-decode-host-compat-v2/w8a8/paired","c8-decode-host-reference-v1/bf16-after/default"):
        path=Path(stage)/tail/"container.cid"
        if path.is_file():
            cid=path.read_text().strip()
            if re.fullmatch("[a-f0-9]{64}",cid):
                return cid


def monitor(args):
    t0=time.monotonic()
    runs=[]
    while not args.rc.exists() and time.monotonic()-t0<args.limit:
        cid=locate(args.log)
        if not cid:
            time.sleep(2)
            continue
        t=time.monotonic()
        obs=[sample(args.board,i,cid) for i in (0,1)]
        runs.append([round(t-t0,1),*obs])
        while not args.rc.exists() and time.monotonic()-t<args.interval:
            time.sleep(1)
    return dict(board=args.board,interval_s=args.interval,completed=args.rc.exists(),
                fields=["own","other","unknown"],samples=runs,
                dual_present=sum(int(a[0]>0 and b[0]>0) for _,a,b in runs),
                conflict=sum(int(a[1]+b[1]>0) for _,a,b in runs),
                uncertain=sum(int(a[2]+b[2]>0) for _,a,b in runs))


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("log",type=Path)
    cli.add_argument("rc",type=Path)
    cli.add_argument("board",type=int,choices=range(8))
    cli.add_argument("--interval",type=int,default=30)
    cli.add_argument("--limit",type=int,default=6300)
    args=cli.parse_args()
    if args.interval<10 or not 10<=args.limit<=7200:
        cli.error("use a limited observation window and at least 10 seconds between samples")
    print(json.dumps(monitor(args),separators=(",",":")))
