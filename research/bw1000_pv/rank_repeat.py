"""Test split and integrated Decode on one prepared, immutable checkout.

Use the original next_run.py plan, runner, build, prefill proofs and cases.
Each run must use the real shadow proofs captured with its own graph. No
binary or output is patched. Change launch order on a second qualification.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def requests(command, root, order):
    if set(order)!={"candidate","split","v1119"} or len(order)!=3:
        raise ValueError("Require one of each arm")
    key=Path(root).resolve()
    plans={}
    for c in command:
        if c.count("--out")!=1 or c.count("stage")!=1:
            raise ValueError("Expected one stage in each runner command")
        dest=Path(c[c.index("--out")+1])
        if dest.parent.resolve()!=key or dest.name not in ("v1119","candidate"):
            raise ValueError("Unexpected stage or root")
        plans[dest.name]=c
    alt=plans["candidate"].copy()
    for option,expected,new in (("--out","candidate","split"),
                                ("--page-proof","mvshadow","control-shadow"),
                                ("--mv-proof","mvshadow","control-shadow")):
        if alt.count(option)!=1:
            raise ValueError(option)
        i=alt.index(option)+1
        if Path(alt[i]).resolve()!=key/expected:
            raise ValueError("Incorrect input for "+option)
        alt[i]=str(key/new)
    i=alt.index("--mv-gate")+1
    if alt.count("--mv-gate")!=1 or alt[i] not in ("81","85","86","87"):
        raise ValueError("An integrated gate is required")
    alt[i]="53"
    plans["split"]=alt
    return [plans[name] for name in order]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entry",type=Path,default=Path(__file__).with_name("next_run.py"))
    ap.add_argument("--order",nargs=3,required=True)
    ap.add_argument("--plan",action="store_true")
    ap.add_argument("options",nargs=argparse.REMAINDER)
    a=ap.parse_args()
    if not __debug__ or a.options[:1]!=["--"] or "--steps" in a.options:
        raise ValueError("Pass next_run options after -- without steps. Enable assertions.")
    options=a.options[1:]
    root=Path(options[options.index("--root")+1]).resolve()
    entry=a.entry.resolve(strict=True)
    assert entry.name=="next_run.py"
    cmd=[sys.executable,"-B",str(entry),*options,"--steps","candidate","v1119","--plan"]
    src=subprocess.check_output(cmd,text=True)
    calls=requests([shlex.split(line) for line in src.splitlines() if line.strip()],root,a.order)
    for c in calls:
        assert Path(c[2])==entry.with_name("runner.py")
        print(shlex.join(c),flush=True)
    if a.plan:
        return
    for name in a.order:
        if (root/name).exists() or (root/name).is_symlink():
            raise FileExistsError(name)
    for name,mode in (("mvshadow",int(options[options.index("--rank-gate")+1])),("control-shadow",53)):
        r=json.loads((root/name/"mv-audit.json").read_bytes())
        assert r["modes"]["gate"]==mode and r["verified"] and r["steps"]==48*127
    os.umask(0o077)
    env=os.environ.copy()
    for k in ("BW1000_ATTENTION_BUILD","BW1000_ATTENTION_FROM","PYTHONOPTIMIZE"):
        env.pop(k,None)
    for c in calls:
        subprocess.run(c,check=True,cwd=entry.parent,env=env)


if __name__=="__main__":
    main()
