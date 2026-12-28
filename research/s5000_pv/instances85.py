"""Record container identity during a handoff, without exporting its environment.

Use on the host. No instrumentation in the model worker. The command accepts a
single active role, or checks all four receipts from the same private scratch.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from alerts85 import write_new
from close85 import ARMS, instance, load
from native85 import LOCK

ROLES=tuple(ARMS.values())
FORMAT=(
    "{{.Id}} {{.State.StartedAt}} {{.Image}} {{.State.Running}} "
    "{{.HostConfig.NetworkMode}} {{.HostConfig.AutoRemove}} "
    '{{range .Config.Env}}{{if eq (index (split . "=") 0) "MTHREADS_VISIBLE_DEVICES"}}{{.}} {{end}}{{end}}'
    "{{range .Mounts}}{{.Destination}}={{.RW}} {{end}}"
)


def active(role,board,run,root):
    if not __debug__:
        raise RuntimeError("Assertions required")
    if role not in ROLES or not re.fullmatch("[0-7]",board) or not re.fullmatch("[a-z0-9][a-z0-9-]{1,22}",run):
        raise ValueError("Expected one role, one board and the current private run ID")
    job=run+"-"+role
    fresh=root/"reports"/job
    if not (fresh/"image-id").is_file() or (fresh/"exit-status").exists():
        raise RuntimeError("Expected a running engine after the image check")
    def inspect(pattern,name):
        return subprocess.check_output(["docker","inspect","--type=container","--format",pattern,name],text=True).strip()
    fields=inspect(FORMAT,"flagos-s5000-"+job).split()
    cid,start,image,running,net,auto,gpu,*mounts=fields
    assert running=="true" and auto=="true" and net=="none"
    assert image==(fresh/"image-id").read_text().strip()==load(LOCK)["image"]["id"]
    assert gpu=="MTHREADS_VISIBLE_DEVICES="+board
    dests=dict(x.split("=",1) for x in mounts)
    assert len(dests)==len(mounts) and dests.pop("/results")=="true" and set(dests.values())=={"false"}
    where=inspect('{{range .Mounts}}{{if eq .Destination "/results"}}{{.Source}}{{end}}{{end}}',cid)
    assert Path(where).samefile(fresh)
    physical=subprocess.check_output(["mthreads-gmi","-i",board,"-cf"],text=True)
    line=re.search(r"(?m)^"+board+r"\s+MTT S5000\s+\|([a-fA-F0-9:.]+)",physical)
    assert line
    obj=dict(role=role,board=board,pci_bus=line[1],container=cid,started=start,
             image=image,network=net,auto_remove=True,readonly=sorted(dests))
    with TemporaryDirectory() as tmp:
        write_new(Path(tmp)/("instance-"+role+".json"),obj)
        assert instance(Path(tmp),role,board)==obj
    return obj


def group(folder,board):
    if not __debug__:
        raise RuntimeError("Assertions required")
    runs=[instance(folder,role,board) for role in ROLES]
    assert len({m["pci_bus"] for m in runs})==1
    for key in ("started","container"):
        assert len({m[key] for m in runs})==len(runs)
    return runs


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("role",choices=(*ROLES,"verify"))
    a=p.parse_args()
    folder=Path(os.environ["PV_SCRATCH"]).resolve(strict=True)
    board=os.environ["GPU"]
    if a.role=="verify":
        runs=group(folder,board)
    else:
        root=Path(os.environ.get("FLAGOS_S5000_ROOT","/data/flagos-qwen3-s5000"))
        row=active(a.role,board,os.environ["PV_RUN"],root)
        target=folder/("instance-"+a.role+".json")
        if target.exists():
            assert load(target)==row, "Retain the old receipt and use a fresh directory"
        else:
            write_new(target,row)
        runs=[row]
    for m in sorted(runs,key=lambda r:r["started"]):
        print(m["role"],m["board"],m["pci_bus"],m["container"][:12],m["started"])
