"""Order of hand-offs in each real post-lowering MMAC loop.
Extract only a dependency summary. Never infer timing by adding counter values.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import re


def label(x):
    name=x.split()[0]
    if name.startswith("v_mmac_i32_16x16x32"): return "M"
    if name.startswith("v_mmac_"): return "other-mmac"
    if name.startswith(("buffer_load","global_load","flat_load")):return "V"
    if name.startswith("ds_read"):return "R"
    if name.startswith("ds_write"):return "W"
    if name=="s_barrier":return "B"
    if name=="s_waitcnt":
        return "".join(f"{k[0]}{n}" for k,n in re.findall(r"([a-z]+)cnt\((\d+)\)",x)) or "?"
    return "."


def loop_members(code,symbols,begin,end):
    """An earlier target may be an exit block laid out before another tile.

    Retain only instructions on a path from the target to this latch. This
    is a static CFG check within the interval, not dynamic instruction counts.
    """
    reverse={}
    seen=set()
    stack=[begin]
    while stack:
        i=stack.pop()
        if i in seen or not begin<=i<=end:
            continue
        seen.add(i)
        words=code[i].split()
        op=words[0]
        jumps=[]
        if op not in ("s_branch","s_endpgm","s_setpc_b64"):
            jumps.append(i+1)
        if "branch" in op and words[-1] in symbols:
            jumps.append(symbols[words[-1]])
        for j in jumps:
            if begin<=j<=end:
                reverse.setdefault(j,set()).add(i)
                stack.append(j)
    if end not in seen:
        return []
    members=set()
    stack=[end]
    while stack:
        i=stack.pop()
        if i not in members:
            members.add(i)
            stack.extend(reverse.get(i,()))
    return sorted(members)


def parse(raw):
    code=[]
    symbols={}
    loops=[]
    branches=[]
    for s in raw.splitlines():
        line=s.partition(";")[0].strip()
        if re.fullmatch(r"\.LBB[0-9_]+:",line): symbols[line[:-1]]=len(code)
        if not re.match(r"^(s|v|ds|global|flat|buffer|scratch)_",line): continue
        code.append(line)
        if "branch" in line.split()[0]:
            name=line.split()[-1]
            if name in symbols:
                branches.append((symbols[name],len(code)-1))
    for begin,end in branches:
        values=[label(code[i]) for i in loop_members(code,symbols,begin,end)]
        if "M" not in values:continue
        reads=values.index("M")
        loops.append(dict(count=len(values),counts=dict(Counter(values)),
                          before_first_M="".join(values[:reads]),
                          op_sequence="".join(values)))
    all_ops=Counter(line.split()[0] for line in code)
    return dict(instructions=len(code),mmac=all_ops["v_mmac_i32_16x16x32_i8"],
                waits=all_ops["s_waitcnt"],barriers=all_ops["s_barrier"],
                scratch=sum(v for k,v in all_ops.items() if k.startswith("scratch_")),loops=loops)


def collect(job):
    records={}
    for file in sorted(job.glob("isa/*.s")):
        key=file.stem
        sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
        assert len(key)==64 and key==sha(file.with_suffix(".hsaco"))
        rec=parse(file.read_text())
        if rec["mmac"]:
            records[key]=dict(source=sha(file),**rec)
    if not records: raise ValueError("no MMAC code objects in this job")
    return records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    out=collect(a.job)
    with a.dest.open("x") as f: json.dump(out,f,allow_nan=False)
    print(len(out))


if __name__=="__main__": main()
