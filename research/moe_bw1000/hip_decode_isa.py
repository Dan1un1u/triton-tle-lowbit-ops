"""Read the final gfx936 instructions from the HIP libraries in a verified run.

Execute without GPUs in the DTK image. Only summaries and digests are printed.
The parallel -S output can differ from the code embedded in the shared object.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def unpack(lib,folder):
    def run(*cmd):
        return subprocess.check_output(cmd,cwd=folder,text=True)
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


def analyze(blob,part):
    sym,=[s for s in blob["symbols"] if part in s]
    start,size=blob["symbols"][sym]
    pos=start+blob["offset"]
    code=blob["image"][pos:pos+size]
    assert len(code)==size
    fields,=[s for s in blob["meta"].split("- .args:") if (sym+".kd") in s]
    attrs={}
    for name in ("group_segment_fixed_size","private_segment_fixed_size","vgpr_count",
                 "sgpr_count","vgpr_spill_count","sgpr_spill_count","wavefront_size"):
        attrs[name]=int(re.search(r"\."+name+r":\s+(\d+)",fields)[1])
    assert attrs["wavefront_size"]==64
    text=blob["dis"].split("<"+sym+">:",1)[1]
    inst=[]
    total=bytearray()
    for line in text.splitlines():
        m=re.search(r"^\s*(\S+).*?//\s+([0-9a-fA-F]+):\s+((?:[0-9a-fA-F]{8}\b\s*)+)",line)
        if not m:continue
        assert int(m[2],16)==start+len(total)
        for word in m[3].split():total.extend(int(word,16).to_bytes(4,"little"))
        inst.append(m[1])
        if len(total)>=size:break
    assert bytes(total)==code and "s_endpgm" in inst and "<unknown>" not in inst
    def where(prefix):
        ids=[i for i,s in enumerate(inst) if s.startswith(prefix)]
        return dict(count=len(ids),first=ids[0],last=ids[-1]) if ids else dict(count=0)
    ops=Counter(inst)
    return dict(symbol=sym,bytes=size,code_sha256=digest(code),resources=attrs,
                n=len(inst),load32=[i for i,s in enumerate(inst) if s=="global_load_dword"],
                spans={k:where(k) for k in ("v_dot4","v_exp_","v_rcp_","global_load_dwordx2",
                      "global_load_dwordx4","s_waitcnt","ds_read","ds_write","s_barrier")},
                unknown=ops.get("<unknown>",0))


def group(d,lib,expected,tags):
    path=d/(lib+".so")
    assert digest(path.read_bytes())==expected
    with tempfile.TemporaryDirectory() as tmp:
        blob=unpack(path,Path(tmp))
        return dict(library=expected,device_elf=digest(blob["image"]),target=blob["target"],
                    entries={key:analyze(blob,name) for key,name in tags.items()})


def collect(d,kind):
    fn=d/("ffn-"+kind+".json")
    rec=read(fn)
    plan=read(d/"ffn-plan.json")
    assert rec["verified"] and rec["sites"]==508 and rec["contracts"]==plan["overlay"]
    assert plan["study"]["verified"] and rec["study"]==plan["study"]["source"]
    assert rec["index"]==plan["index"]
    assert not any(any(v) for v in rec["checks"].values())
    if kind=="compact":
        assert rec["chain_mismatch"]["64"]==0
    bundles={}
    def add(name,tags):
        bundles[name]=group(d,name,rec["libraries"][name],tags)
    def rank(k):return "selected_mvILi2ELi0ELi"+str(k)+"ELi4EE"
    def tail(k):return "tail16ILi60ELi4ELi5ELi"+str(k)+"EE"
    add("ffn_rank",{"10":rank(0)})
    t={64:0}
    if kind=="schedule":t.update({140:16,144:48,148:80,152:144,156:112})
    if kind=="handoff":
        add("ffn_product",{"12":rank(4),"13":rank(5)})
        t.update({140:16,148:80,160:256,164:272,168:336})
    if kind=="step-tail":
        assert rec["diagnostic"] and rec["scale_proof"]["unsupported"]==0
        add("ffn_product",{"13":rank(5)})
        t.update({160:256,164:272,168:336})
        add("ffn_step_tail",{str(k):tail(v) for k,v in (
            (164,272),(172,784),(176,1808),(180,848),(184,1872),(188,2832),(192,3856))})
    add("ffn_tail",{str(k):tail(v) for k,v in t.items()})
    if "prior_compact" in rec:
        assert rec["prior_compact"]==plan["prior_compact"]
        for key,mode,selector in (("ffn_rank","10",rank(0)),("ffn_tail","64",tail(0))):
            h=rec["prior_compact"]["libraries"][key]
            bundles["prior_"+key]=group(d,"prior_"+key,h,{mode:selector})
    return dict(source=rec["study"],record=digest(fn.read_bytes()),verified=True,
                contract=rec["index"],bus=rec["bus"],binary=bundles)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions are required")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run",type=Path)
    ap.add_argument("kind",choices=("compact","schedule","handoff","step-tail"))
    a=ap.parse_args()
    os.environ["PATH"]="/opt/dtk/aillvm/bin:/opt/dtk/bin:"+os.environ["PATH"]
    print(json.dumps(collect(a.run,a.kind),sort_keys=True,allow_nan=False))
