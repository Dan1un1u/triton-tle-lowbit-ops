"""Counterbalance two Decode changes on a prepared, immutable panel build.

Each arm gets a new shadow graph and a timed graph. The row correction also
changes the Prefill O encoder. Page order affects Decode only. All data paths
apart from those two switches come from the identical next_run receipt.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ARMS = {"rows":("serial",True), "plain":("serial",False),
        "stagger":("flip8",False), "repeat":("flip8",True)}


def field(command, key):
    if command.count(key)!=1 or command.index(key)+1>=len(command):
        raise ValueError(key)
    return command[command.index(key)+1]


def derive(commands,root,labels,parts):
    if not labels or len(labels)!=len(set(labels)) or not set(labels)<=set(ARMS):
        raise ValueError("Invalid comparison order")
    root=Path(root).resolve()
    paths={}
    for c in commands:
        dest=Path(field(c,"--out"))
        if dest.parent.resolve()!=root or dest.name not in {"dot","mvshadow","fixed"}:
            raise ValueError("Unexpected next_run stage")
        paths[dest.name]=c
    if set(paths)!={"dot","mvshadow","fixed"} or len(commands)!=3:
        raise ValueError("Plan must contain mv and fixed steps only")
    answer=[]
    for label in labels:
        page,use_rows=ARMS[label]
        prefix=root/("flow-"+label)
        for stage in ("mvshadow","fixed"):
            if stage not in parts:
                continue
            cmd=list(paths[stage])
            assert field(cmd,"--decode-pages")=="flip8" and field(cmd,"--mv-gate") in ("53","87")
            assert cmd.count("--o-rows")==1 and "--solo" in cmd
            assert field(cmd,"--mv-op")==str(root/"dot")
            assert field(cmd,"--page-op")==str(root/"pages")
            assert field(cmd,"--verified")==str(root/"op")
            cmd[cmd.index("--decode-pages")+1]=page
            if not use_rows:
                cmd.remove("--o-rows")
            cmd[cmd.index("--out")+1]=str(prefix/stage)
            if stage=="fixed":
                assert "--timeline" in cmd and "--mv-shadow" not in cmd
                for key in ("--page-proof","--mv-proof"):
                    assert field(cmd,key)==str(root/"mvshadow")
                    cmd[cmd.index(key)+1]=str(prefix/"mvshadow")
            else:
                assert "--mv-shadow" in cmd and "--page-shadow" in cmd
            answer.append(cmd)
    return answer


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entry",type=Path,default=Path(__file__).with_name("next_run.py"))
    ap.add_argument("--order",nargs="+",choices=tuple(ARMS),default=list(ARMS))
    ap.add_argument("--parts",nargs="+",choices=("mvshadow","fixed"),default=["mvshadow","fixed"])
    ap.add_argument("--plan",action="store_true")
    ap.add_argument("options",nargs=argparse.REMAINDER)
    a=ap.parse_args()
    if not __debug__ or a.options[:1]!=["--"] or "--steps" in a.options or "--plan" in a.options:
        raise ValueError("Pass next_run options after -- without steps or plan. Enable assertions.")
    options=a.options[1:]
    root=Path(field(options,"--root")).resolve()
    entry=a.entry.resolve(strict=True)
    assert entry.name=="next_run.py"
    cmd=[sys.executable,"-B",str(entry),*options,"--steps","mv","fixed","--plan"]
    raw=subprocess.run(cmd,check=True,text=True,capture_output=True).stdout.splitlines()
    calls=derive([shlex.split(line) for line in raw if line],root,a.order,a.parts)
    for c in calls:
        assert Path(c[2])==entry.with_name("runner.py")
        out=Path(field(c,"--out"))
        if out.resolve()!=out or (not a.plan and (out.exists() or out.is_symlink())):
            raise FileExistsError(out)
        print(shlex.join(c),flush=True)
    if a.plan:
        return
    os.umask(0o077)
    env=os.environ.copy()
    for key in ("BW1000_ATTENTION_BUILD","BW1000_ATTENTION_FROM","PYTHONOPTIMIZE"):
        env.pop(key,None)
    for c in calls:
        dst=Path(field(c,"--out"))
        dst.parent.mkdir(exist_ok=True,mode=0o700)
        subprocess.run(c,check=True,cwd=entry.parent,env=env)


if __name__=="__main__":
    main()
