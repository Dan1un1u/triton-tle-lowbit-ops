"""Read the installed gfx936 images. Query driver ceilings, not sampled utilization."""
from hashlib import sha256
from pathlib import Path
import os
import re
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace


def unpack(lib,folder):
    def run(*cmd):
        env=dict(os.environ,PATH="/opt/dtk/aillvm/bin:/opt/dtk/bin:"+os.environ["PATH"])
        return subprocess.check_output(cmd,cwd=folder,text=True,env=env)
    run("llvm-objcopy","--dump-section=.hip_fatbin=bundle",str(lib.resolve()),"copy")
    names=run("clang-offload-bundler","--type=o","--list","--input=bundle").splitlines()
    arch,=[s for s in names if s.startswith("hip") and "--gfx936" in s]
    run("clang-offload-bundler","--type=o","--unbundle","--input=bundle",
        "--targets="+arch,"--output=image")
    image=(folder/"image").read_bytes()
    assert image[:4]==b"\x7fELF"
    sections=run("llvm-readelf","-SW","image")
    m=re.search(r"\]\s+\.text\s+PROGBITS\s+(\w+)\s+(\w+)",sections)
    delta=int(m[2],16)-int(m[1],16)
    entries={}
    for line in run("llvm-readelf","-sW","image").splitlines():
        words=line.split()
        if len(words)==8 and words[3]=="FUNC" and words[6]!="UND":
            addr,n=int(words[1],16),int(words[2])
            if n:entries[words[-1]]=(addr,n)
    return dict(target=arch,image=image,offset=delta,symbols=entries,
                meta=run("llvm-readelf","--notes","image"),dis=run("llvm-objdump","-d","image"))


def bound(k,groups,allocation):
    from ffn_isa import occupancy
    threads=k.metadata.num_warps*64
    result=occupancy(k,threads,allocation)
    if not result or result.get("blocks_per_cu",0)<=0:raise RuntimeError(("occupancy query",result))
    return dict(program=sha256(k.asm["hsaco"]).hexdigest(),symbol=k.name,groups=groups,
                threads=threads,lds=allocation,**result)


def linked(libraries):
    """Only for 13/164. No extra launch or replacement of the HIP entries."""
    result={}
    for part,lib,tag,groups,waves in (
        ("productgate","ffn_product","selected_mvILi2ELi0ELi5ELi4EE",768,2),
        ("producttail","ffn_tail","tail16ILi60ELi4ELi5ELi272EE",128,8)):
        path=Path(lib+".so")
        assert sha256(path.read_bytes()).hexdigest()==libraries[lib]
        with TemporaryDirectory() as tmp:
            image=unpack(path,Path(tmp))
        symbol,=[k for k in image["symbols"] if tag in k]
        entry=SimpleNamespace(name=symbol,asm={"hsaco":image["image"]},
                              metadata=SimpleNamespace(num_warps=waves))
        result[part]=bound(entry,groups,0)
    return result
