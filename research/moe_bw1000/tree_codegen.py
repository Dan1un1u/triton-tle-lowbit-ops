"""Read the actual HCU IR used at the eight-expert weighted merge.

No absolute build paths, source locations or test inputs are exported.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layouts(text,width):
    defs={k:dict(zip(("sizePerThread","threadsPerWarp","warpsPerCTA","order"),
                   (list(map(int,t.split(","))) for t in fields),strict=True))
          for k,*fields in re.findall(
              r"(#\w+) = #ttg.blocked<\{sizePerThread = \[([0-9, ]+)\], threadsPerWarp = \[([0-9, ]+)\], "
              r"warpsPerCTA = \[([0-9, ]+)\], order = \[([0-9, ]+)\]",text)}
    x=re.findall(r"(?:hcug.buffer_load|tt.load).*?tensor<8x"+str(width)+r"xbf16, (#\w+)>",text)
    incoming="4x2x2048" if width==2048 else "8x256"
    y=re.findall(r"\}\) : \(tensor<"+incoming+r"xf32, (#\w+)>\) -> ",text)
    assert len(x)==len(y)==1,(width,x,y)
    return dict(read=defs[x[0]],first_sum=defs[y[0]])


def gather(root):
    lab=root/"ffn-tree.json"
    if not lab.is_file(): lab=root/"ffn-stripe-out.json"
    data=json.loads(lab.read_bytes())
    assert data["verified"] and data["diagnostic"]
    source={digest(f):f for f in root.rglob("_order_read.hsaco")}
    compiled={}
    for name,info in data["binaries"].items():
        key,part=name.rsplit("_",1)
        if part not in ("next","mix") or key not in ("xor_column","raw_xor","hint_xor"):continue
        sha=info["sha256"]
        ir=source[sha].with_suffix(".ttgir")
        code=data["instructions"][name] if "instructions" in data else data["isa"][sha]
        assert code["sha256"]==sha and code["name"]=="_order_read"
        entry=layouts(ir.read_text(),2048 if part=="next" else 256)
        entry.update(hsaco=sha,ttgir=digest(ir),lds=code["lds"],vgprs=code["vgprs"],spills=code["spills"],
                     opcodes={k:v for k,v in code["static"].items() if k.startswith(
                         ("buffer_load","global_load","v_pk_add_f32","v_add_f32","ds_"))})
        compiled[name]=entry
    assert len(compiled)==(6 if "instructions" in data else 4)
    return dict(source=data["study"],device=data["bus"],report=digest(lab),kernels=compiled)


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser()
    p.add_argument("job",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    report=gather(a.job)
    a.output.write_text(json.dumps(report,allow_nan=False,indent=1)+"\n")
