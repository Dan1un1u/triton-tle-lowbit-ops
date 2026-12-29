"""Replay captured TTIR on CPU, including post-lowering .text comparisons. No GPU."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile
import warnings

import struct
def code(raw):
 assert raw[:6]==b"\x7fELF\x02\x01"
 start=struct.unpack_from("<Q",raw,40)[0]
 entry,n,strings=struct.unpack_from("<HHH",raw,58)
 def sect(i):
    return struct.unpack_from("<IIQQQQ",raw,start+entry*i)
 table=sect(strings)[4]
 for i in range(n):
    name,ty,flag,addr,off,sz=sect(i)
    if raw[table+name:table+name+6]==b".text\0": return raw[off:off+sz]
 raise ValueError("No .text in HSACO")


def analyze(body,asm,lds):
    freq=Counter(re.findall(r"^\s*((?:s|v|ds|buffer|global|flat|scratch)_\w+)",asm,re.M))
    want=("NumVgprs","ScratchSize","Occupancy","NumSgprs")
    stats={key:int(value) for key,value in re.findall(
        r"; (\w+): (\d+)",asm) if key in want}
    if "NumVgprs" not in stats:
        reg=re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)",asm)
        if reg: stats["NumVgprs"]=int(reg[1])
    return dict(text=sha256(body).hexdigest(),length=len(body),lds=lds,**stats,
                count=sum(freq.values()),instructions={k:v for k,v in freq.items()
                    if re.search("mmac|wait|barrier|scratch|^(ds|buffer|global|flat)_",k)})


def cache_hint(source,setting):
    # This experiment is restricted to the INT8 operand tiles and the
    # BF16 output of the packed projection. Do not touch scale/ID loads.
    op,hint=setting.split("_")[1:]
    assert (op,hint) in (("store","cs"),("store","wt"),("load","cg"),("load","cv"))
    ty="i8" if op=="load" else "bf16"
    changed=[]
    count=0
    for line in source.splitlines(keepends=True):
        if "tt."+op+" " in line and "!tt.ptr<"+ty+">" in line:
            assert "cacheModifier" not in line and " : tensor<" in line
            line=line.replace(" : tensor<"," cacheModifier = "+hint+" : tensor<",1)
            count+=1
        changed.append(line)
    assert count
    return "".join(changed),count


def compile_one(f,setting):
    from triton.backends.compiler import GPUTarget
    import triton
    src=json.loads(f.with_suffix(".json").read_bytes())
    target=GPUTarget(**src["target"])
    assert (target.backend,target.arch,target.warp_size)==("hip","gfx936",64)
    kwargs={k:src[k] for k in ("num_warps","num_stages","enable_fp_fusion","sched_latency","kpack") if k in src}
    assert not kwargs["enable_fp_fusion"]
    if setting=="delay": kwargs["sched_latency"]="mmac5-ds6"
    elif setting=="default": kwargs["sched_latency"]="none"
    elif setting=="lds": kwargs["async_copy_use_single_buffer"]=False
    elif setting=="prefetch": kwargs["schedule_hint"]="local-prefetch"
    elif setting=="scalar": kwargs["optimize_epilogue"]=False
    elif setting=="epi": kwargs["optimize_epilogue"]=True
    elif setting=="memory": kwargs["schedule_hint"]="memory-bound-attention"
    elif setting=="stages3": kwargs["num_stages"]=3
    elif setting=="stages1": kwargs["num_stages"]=1
    elif setting=="wasp":
        kwargs.update(wasp_enabled=True,wasp_num_load_warps=4,wasp_num_mma_warps=kwargs["num_warps"])
    elif setting=="kpack2": kwargs.update(kpack=2)
    else: assert setting.startswith("cache_") or setting in ("control","range_none","range_x","range_w","range_out")
    base=f.with_suffix(".hsaco").read_bytes()
    changes=0
    if setting.startswith("cache_"):
        changed,cache_ops=cache_hint(f.read_text(),setting)
        with tempfile.TemporaryDirectory() as tmp:
            ablation=Path(tmp)/f.name
            ablation.write_text(changed)
            built=triton.compile(str(ablation),target=target,options=kwargs)
    elif setting.startswith("range_"):
        # Only remove a proof. Never assert that a pointer is narrower than
        # its true allocation. The data and the runner remain untouched.
        marker=", tt.pointer_range = 32 : i32"
        source=f.read_text()
        key=setting.split("_",1)[1]
        if key=="none":
            changed=source.replace(marker,"")
        else:
            target_name={"x":"X","w":"W","out":"Y"}[key]
            changed=re.sub(r"(%"+target_name+r": !tt\.ptr<\w+> \{[^}]*?)"+re.escape(marker),
                           r"\g<1>",source)
        changes=source.count(marker)-changed.count(marker)
        assert changes>0 and (key=="none" or changes==1)
        with tempfile.TemporaryDirectory() as tmp:
            ablation=Path(tmp)/f.name
            ablation.write_text(changed)
            built=triton.compile(str(ablation),target=target,options=kwargs)
    else:
        built=triton.compile(str(f),target=target,options=kwargs)
    text=code(built.asm["hsaco"])
    result=analyze(text,built.asm["amdgcn"],built.metadata.shared)
    result.update(original=sha256(base).hexdigest(),source=sha256(f.read_bytes()).hexdigest(),
                  match=text==code(base),mode=setting,options=kwargs,kernel=f.stem)
    if changes: result["removed_pointer_proofs"]=changes
    if setting.startswith("cache_"):
        result.update(hints=cache_ops,ir_sha256=sha256(changed.encode()).hexdigest())
    return result


if __name__=="__main__":
    warnings.filterwarnings("ignore",message="Skipping triton backend.*")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache",type=Path)
    parser.add_argument("name",help="TTIR stem, eg _square_panels")
    parser.add_argument("setting")
    parser.add_argument("--sha",help="Select original HSACO by a nonambiguous SHA prefix")
    a=parser.parse_args()
    f,=tuple(v for v in a.cache.glob("*/"+a.name+".ttir") if not a.sha or
             sha256(v.with_suffix(".hsaco").read_bytes()).hexdigest().startswith(a.sha))
    b=compile_one(f,a.setting)
    print(json.dumps(b),flush=True)
    if a.setting=="control": assert b["match"],"recompile did not match executable section"
