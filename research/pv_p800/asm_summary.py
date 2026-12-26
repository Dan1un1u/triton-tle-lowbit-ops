"""Summarize matched XCC assembly for provenance, without redistributing objects."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

STEM="p800_history_640_depth3"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inspect(root):
    path=root/STEM
    asm=path.with_suffix(".s").read_text()
    target=root/"long_variant"/(STEM+".xpubin")
    data=path.with_suffix(".sections").read_text()
    objdump=path.with_suffix(".objdump-status").read_text().strip()
    version=path.with_suffix(".version").read_text().splitlines()[0]
    assert digest(target)==digest(path.with_suffix(".audit.xpubin"))
    assert "KUNLUNXIN" in version
    section=re.search(r"\.text\."+STEM+r"\s+PROGBITS\s+\w+\s+\w+\s+([A-Fa-f0-9]+)",data)
    assert section
    ops=Counter()
    pcs={}
    modes=Counter()
    for n,raw in enumerate(asm.splitlines(),1):
        instruction=raw.split("#",1)[0].strip()
        if not instruction or instruction.startswith(".") or instruction.endswith(":"):
            continue
        key=instruction.split()[0]
        if not re.fullmatch("[a-z0-9_.]+",key):
            continue
        ops[key]+=1
        marker=key
        if key in ("mm","mm_acc"):
            marker=key+"("+instruction.rsplit(",",1)[1].strip()+")"
            modes[marker]+=1
        if marker not in pcs and key in ("mm","mm_acc","mm_cfg","dsmul","dma_run","xwait","xfence","shuffle_coa"):
            pcs[marker]=dict(line=n,instruction=instruction)
    assert modes["mm(44)"] and modes["mm_acc(5)"]
    return dict(compiler=version,source_sha=digest(root/(STEM+".xpu")),binary_sha=digest(target),
        exact_xpubin_rebuild=True,asm_sha=digest(path.with_suffix(".s")),elf_text_bytes=int(section[1],16),
        disassembler="unknown architecture" if "unknown architecture" in objdump else ("ok" if not objdump else "unavailable"),
        folded_spill_sites=asm.count("Folded Spill"), folded_reload_sites=asm.count("Folded Reload"),
        static_sites=dict(sorted(ops.items())),matrix_sites=modes,example=pcs)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("pairs",nargs="+",help="tag=prepared directory, after lab.sh asm")
    args=p.parse_args()
    summary={}
    for pair in args.pairs:
        label,folder=pair.split("=",1)
        assert label not in summary
        summary[label]=inspect(Path(folder))
        print(label, summary[label]["elf_text_bytes"], dict(summary[label]["matrix_sites"]))
    args.output.write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
