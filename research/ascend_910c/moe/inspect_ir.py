"""Report static IR call sites and disassembly coverage, never dynamic cycle counts."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import llvmlite.binding as llvm


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def census(path):
    module=llvm.parse_bitcode(path.read_bytes())
    module.verify()
    calls = {}
    for fn in module.functions:
        if fn.is_declaration:
            continue
        names = re.findall(r"\bcall [^@]*?@llvm\.hivm\.([A-Za-z0-9_.]+)\(",str(fn))
        if names:
            calls[fn.name] = dict(Counter(names))
    assert calls
    return dict(sha256=sha(path), calls=calls)


def disassembly(path):
    lines = [s for s in path.read_text().splitlines() if re.match(r"\s*[0-9a-f]+:\s",s)]
    return dict(slots=len(lines),unavailable=sum("<not available>" in s for s in lines))


def inspect_candidates(folder):
    """Verify the exact build manifest, use companion LLVM bitcode without retargeting."""
    import subprocess
    pins={k:v for v,k in (x.split() for x in (folder/"objects.sha256").read_text().splitlines())}
    res=dict(objects={},llvm={},listing={})
    for obj in sorted(folder.glob("moe_*.o")):
        bc=obj.with_suffix(".bc")
        if sha(obj)!=pins[obj.name] or sha(bc)!=pins[bc.name]:
            raise ValueError("mismatched build backing " + obj.name)
        res["objects"][obj.name]=pins[obj.name]
        res["llvm"][bc.name]=census(bc)
        listing=Path(obj.stem+".listing")
        with listing.open("x") as f:
            subprocess.run(["llvm-objdump","-d",str(obj)],stdout=f,check=True)
        res["listing"][listing.name]=disassembly(listing)
    if set(res["objects"])!={n for n in pins if n.endswith(".o")} or not res["objects"]:
        raise ValueError("manifest and vector directory disagree")
    return res


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument("--objects",type=Path)
    args=cli.parse_args()
    if args.objects:
        res=inspect_candidates(args.objects)
    else:
        res=dict(objects={name:sha(name) for name in ["cube.o","div.o","/live/route-scaled.o","/vec/moe_expand.o"]},
                 llvm={p.name:census(p) for p in Path().glob("*.bc")},
                 listing={p.name:disassembly(p) for p in Path().glob("*.listing")})
    Path("summary.json").write_text(json.dumps(res,indent=2,sort_keys=True)+"\n")
    print("IR",list(res["llvm"]), res["listing"])
