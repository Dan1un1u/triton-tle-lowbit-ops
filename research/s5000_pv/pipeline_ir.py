"""Verify MP31 compiler intrinsic order. This is not hardware timing or assembly."""
from pathlib import Path
import re
import json
import argparse


def inspect(directory,name):
    meta=json.loads((directory/(name+".json")).read_text())
    lines=(directory/(name+".ll")).read_text().splitlines()
    pv="fmma" if name.startswith("fp-") else "e4m3"
    tags=[]
    rows=[]
    for row,s in enumerate(lines,1):
        m=re.search(r"\bcall .*?@llvm[.]musa[.]([^(]+)\((.*)",s)
        if not m:
            continue
        op,args=m.groups()
        if op=="sqmma.smma.m32n64k128.mma":
            label="QK"
        elif op=="sqmma."+pv+".m32n128k64.mma":
            label="PV"
        elif op=="tce.wait.group":
            label="wait"+re.match(r"i32 (\d+)\)",args)[1]
        elif op=="tce.commit.group":
            label="commit"
        elif op=="exp2.f.bst4":
            label="exp"
        elif op=="vote.any.sync":
            label="vote"
        elif op=="f2e4m3.rn.bst4":
            label="pack"
        else:
            continue
        tags.append(label)
        rows.append(row)
    # Startup QK and last PV are outside the steady transition.
    assert tags.count("QK")==tags.count("PV")==2
    lo=tags.index("QK",tags.index("QK")+1)
    hi=tags.index("PV",tags.index("PV")+1)
    expected=["QK","commit","PV","commit"]
    late="postexp" in name.split("-")
    expected+=(["wait1"] if late else ["wait0"])+["exp"]*4
    expected+=(["wait0"] if late else [])+["vote"]
    if "bypass" in name.split("-"):
        # First warp-wide trigger, then independent tests for lane rows 0 and 1.
        expected+=["vote","vote"]
    if pv=="e4m3":
        expected+=["pack"]*4
    assert expected==tags[lo:hi],(name,tags[lo:hi])
    return dict(sha256=meta["sha256"],pv=pv,wait_after_exponents=late,
                ir_lines=rows[lo:hi],sequence=tags[lo:hi])


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    data={f.stem:inspect(args.directory,f.stem) for f in sorted(args.directory.glob("*.ll"))}
    assert data and len({x["sha256"] for x in data.values()})==len(data)
    args.out.write_bytes((json.dumps(data,indent=2)+"\n").encode())
    for k,v in data.items():
        print(k," ".join(v["sequence"]))
