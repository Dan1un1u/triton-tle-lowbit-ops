"""Disassemble the exact HSACOs bound by a successful FFN lab proof.

Run in the pinned image on a read-only lab directory. Counts describe the
entire code object including short-row branches. They are not elapsed cycles.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess


def instructions(text):
    names=[]
    for line in text.splitlines():
        token=line.split("//")[0].strip()
        if not token:
            continue
        first=token.split()[0]
        if first.startswith(("s_","v_","ds_","flat_","global_","buffer_","scratch_")):
            names.append(first)
    return Counter(names)


def disassemble(job,which,dump):
    raw=(job/"ffn-lab.json").read_bytes()
    q=json.loads(raw)
    assert q["verified"] and q["tests"] and all(
        t["checks"][key]["exact"] for t in q["tests"] for key in q["arms"])
    index={hashlib.sha256(p.read_bytes()).hexdigest():p
           for p in (job/"triton-cache").rglob("*.hsaco")}
    mcpu=q["device"]["gcnArchName"].split(":")[0]
    result=dict(source=q["study"],lab_sha256=hashlib.sha256(raw).hexdigest(),target=mcpu,
                disassembler=subprocess.check_output([dump,"--version"],text=True).splitlines()[0],
                stage=which,objects={})
    for name in q["arms"]:
        item=q["binaries"][name][which]
        digest=item["sha256"]
        entry=q["isa"][digest]
        assert entry["sha256"]==digest and index[digest].stat().st_size==item["size"]
        text=subprocess.check_output([dump,"-d","--mcpu="+mcpu,str(index[digest])],text=True)
        counts=instructions(text)
        dot="v_mmac_i32_16x16x32_i8"
        assert counts[dot]>0 and counts[dot]==entry["static"][dot]
        assert not any(n.startswith("v_mmac") and n!=dot for n in counts)
        f32={k:v for k,v in counts.items() if k.startswith(("v_mul_f32","v_pk_","v_fma_f32",
                  "v_fmac_f32","v_cvt_f32_i32","v_mmac","ds_","scratch_","v_perm","v_mov_b32"))}
        result["objects"][name]=dict(**item,lds=entry["lds"],wave_limit=entry["limit"],
                                     static=f32)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",type=Path)
    p.add_argument("which",choices=("gate","down"))
    p.add_argument("--dump",default="/opt/dtk/aillvm/bin/llvm-objdump")
    a=p.parse_args()
    print(json.dumps(disassemble(a.job,a.which,a.dump),allow_nan=False))
