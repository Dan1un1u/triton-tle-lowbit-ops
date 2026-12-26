"""Cross-link XPU compiler stages to the exact four device-tested ELF hashes.

Operator walk is a structural fingerprint only. Neither an equal operation
sequence nor different resource-error labels identify the first wrong pass.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def count(root):
    record=read(root/"record.json")
    assert record["cores"]==64
    stages=record["stages"]
    outputs={}
    for n in ("initial.mlir","ttir","ttxir"):
        f=root/(n+".ops.json")
        seq=read(f)
        outputs[n]=dict(order=digest(f),count=len(seq),ops=dict(Counter(seq)))
    llir=root/"llir"
    assert digest(llir)==stages["llir"]["sha"] and llir.stat().st_size==stages["llir"]["size"]>0
    text=llir.read_text()
    calls=Counter(re.findall(r"\bcall .*?@llvm\.xpu\.([^(]+)",text))
    ops=dict(calls)
    stores=re.findall(r"^\s*store\s+float\s+[^\n]*addrspace\(1\)",text,re.M)
    address_loads=re.findall(r"^.*?load i32, ptr addrspace\(2\)",text,re.M)
    bounds=[int(x) for x in re.findall(r"icmp\b[^\n]*?ult i64 %\w+, (\d+)",text)]
    return dict(sdnn=record["sdnn"],src=record["source"],elf=stages["elf"]["sha"],
                xpubin=stages["xpubin"]["sha"],ir=outputs,llir=digest(llir),calls=ops,
                scalar_global_stores=len(stores),i32_onchip_loads=len(address_loads),
                loop_limits=bounds)


def check(path,evidence):
    control=evidence/"selector.json"
    direct=read(control)["sdnn"]["rows"]
    arms={}
    for suffix,label in (("on","on_banks"),("off","off_banks"),("ron","on_linear"),("roff","off_linear")):
        item=count(path/("st3-"+suffix))
        observed=direct[label]
        assert observed["sdnn"]==item["sdnn"] and observed["cores"]==64
        assert observed["source_hash"]==item["src"] and observed["elf_hash"]==item["elf"]
        assert observed["guard_elements"]==16384
        arms[label]=dict(**item,device={k:observed[k] for k in ("elements","written","exact")})
    equal={}
    for case in ("banks","linear"):
        left,right=arms["off_"+case],arms["on_"+case]
        assert left["src"]==right["src"] and left["elf"]!=right["elf"]
        equal[case]={s:left["ir"][s]==right["ir"][s] for s in left["ir"]}
    item=arms["on_banks"]
    more={k:count(path/("op4-"+k)) for k in ("indices-on","indices-off","halfplanes-on")}
    failures={}
    for name,phase,detail in (
        ("halfplanes-off","make_llir","IndexError: map::at"),
        ("regroup-off","ConvertTritonToTritonXPU","OutOfResources: out of resource: uni_sram"),
        ("regroup-on","TritonSDNNLegalize","OutOfResources: out of resource: uni_sram")):
        f=path/("op4-"+name+".log")
        raw=f.read_text(errors="replace")
        assert phase in raw and detail in raw
        bad='perm.size() == 2 && perm[0] == 1 && perm[1] == 0 && "Unsupported permutation"'
        if name=="regroup-on":
            assert bad in raw and "LinalgTransposeOpConverter" in raw
        failures[name]=dict(log=digest(f),phase=phase,exception=detail,
                            assertion=bad if name=="regroup-on" else None)
    return dict(selector=digest(control),targets=arms,operation_order_equal=equal,offline=more,failures=failures)


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("evidence",type=Path)
    o=a.parse_args()
    report=check(o.root,o.evidence)
    item=report["targets"]["on_banks"]
    print(report["operation_order_equal"],item["loop_limits"],item["scalar_global_stores"],item["i32_onchip_loads"])
    (o.evidence/"lowering.json").write_bytes((json.dumps(report,allow_nan=False,separators=(",",":"))+"\n").encode())
