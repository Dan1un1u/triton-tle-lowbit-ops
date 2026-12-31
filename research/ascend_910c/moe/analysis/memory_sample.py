"""Read-only process memory snapshots alongside local vLLM runs.

Report NPU SMI's MB field as printed. A sample is never a guaranteed peak.
The only accepted samples are from processes in the stage's own container.
The separate board observer remains authoritative for contamination checks.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here if (here/"board_sample.py").is_file() else here.parent))
from board_sample import locate


def observation(text,cid,proc=Path("/proc")):
    if not cid or not re.fullmatch("[0-9a-f]{64}",cid):
        raise ValueError("missing container identity")
    ids=set()
    total=0
    for line in text.splitlines():
        found=re.search(r"Process id:\s*(\d+)\s+.*?Process memory\(MB\):\s*(\d+)",line)
        if not found:
            continue
        pid,mem=found.groups()
        try:
            cgroup=(proc/pid/"cgroup").read_text()
        except OSError:
            continue
        if cid not in cgroup:
            continue
        if pid in ids or int(mem)<1:
            return None
        ids.add(pid)
        total+=int(mem)
    return total if ids else None


def snapshot(board,die,cid):
    try:
        text=subprocess.check_output(["npu-smi","info","-t","proc-mem","-i",str(board),"-c",str(die)],
                                     text=True,timeout=8,stderr=subprocess.DEVNULL)
    except (OSError,subprocess.SubprocessError):
        return None
    return observation(text,cid)


def track(logs,board,end,seconds,limit):
    if not logs or len({str(f.resolve()) for f in logs})!=len(logs):
        raise ValueError("expected distinct run logs")
    codes=[f.with_suffix(".rc") for f in logs]
    t0=time.monotonic()
    data=[[] for _ in logs]
    while time.monotonic()-t0<limit and not end.exists():
        if all(c.is_file() for c in codes):
            break
        current=[i for i,f in enumerate(logs) if f.exists() and not codes[i].exists()]
        if len(current)>1:
            raise RuntimeError("overlapping stages, check the inputs")
        if not current:
            time.sleep(2)
            continue
        i=current[0]
        cid=locate(logs[i])
        if cid is None:
            time.sleep(2)
            continue
        start=time.monotonic()
        values=[snapshot(board,j,cid) for j in (0,1)]
        data[i].append([round(start-t0,1),*values])
        while not codes[i].exists() and not end.exists() and time.monotonic()-start<seconds:
            time.sleep(1)
    rows=[]
    for f,c,samples in zip(logs,codes,data):
        rows.append(dict(group=f.parent.name,arm=f.stem,succeeded=c.exists() and c.read_text().strip()=="0",
                         samples=samples))
    return dict(board=board,sample_interval_s=seconds,fields=["elapsed_s","own0_MB","own1_MB"],runs=rows)


def checked_memory(report,expected):
    """Join samples by board and per-group arm; no timing threshold involved."""
    from statistics import median
    if report["fields"]!=["elapsed_s","own0_MB","own1_MB"] or report["sample_interval_s"]<=0:
        raise ValueError("unknown monitor protocol")
    rows={}
    for x in report["runs"]:
        key=(x["group"],x["arm"])
        if key in rows or not x["succeeded"] or expected.get(key)!=report["board"]:
            raise ValueError("board, arm or completion")
        both=[pair for t,*pair in x["samples"] if len(pair)==2 and None not in pair]
        if not both or any(type(n) is not int or n<1 for pair in both for n in pair):
            raise ValueError("missing process memory")
        rows[key]=dict(samples=len(both),maximum_MB=list(map(max,zip(*both))),
                       median_MB=list(map(median,zip(*both))))
    if set(rows)!=set(expected):
        raise ValueError("incomplete sweep")
    return rows


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("board",type=int)
    cli.add_argument("marker",type=Path)
    cli.add_argument("logs",nargs="+",type=Path)
    cli.add_argument("--interval",type=int,default=29)
    cli.add_argument("--limit",type=int,default=24000)
    a=cli.parse_args()
    if min(a.interval,a.limit)<1 or a.board<0:
        cli.error("invalid duration or board")
    print(json.dumps(track(a.logs,a.board,a.marker,a.interval,a.limit),allow_nan=False))
