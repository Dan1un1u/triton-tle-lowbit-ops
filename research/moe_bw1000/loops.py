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


def parse(raw):
    code=[]
    symbols={}
    loops=[]
    for s in raw.splitlines():
        line=s.partition(";")[0].strip()
        if re.fullmatch(r"\.LBB[0-9_]+:",line): symbols[line[:-1]]=len(code)
        if not re.match(r"^(s|v|ds|global|flat|buffer|scratch)_",line): continue
        code.append(line)
        if "branch" in line.split()[0]:
            name=line.split()[-1]
            if name in symbols:
                values=list(map(label,code[symbols[name]:]))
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
