"""M185-187. Check output ownership and compiler allocation, without a GPU launch."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import tempfile

MODULES={"rows":("rows64",8,1,16),"sections":("resident",6,3,8),"sixparts":("resident",6,6,8)}


def fragment(lane):
    l=lane&15
    return (4*(l%4)+l//4)*4+lane//16


def owner(name):
    """Injective Gate/Up mapping and one physical code writer for all columns."""
    symbol,n,parts,waves=MODULES[name]
    cols=768//(parts*waves)
    assert sorted(map(fragment,range(64)))==list(range(64))
    pairs=[]
    for stage in range(parts):
        for wave in range(waves):
            for atom in range(cols//16):
                f=(stage*waves+wave)*(cols//16)+atom
                base=(f//8)*256+16*(f%8)
                if name=="rows":
                    assert base==((3*wave+atom)//8)*256+16*((wave*3+atom)%8)
                elif name=="sections":
                    assert base==stage*512+(wave//4)*256+(wave%4)*32+16*atom
                else:
                    assert base==stage*256+wave*16
                for k in range(16):
                    pairs.append((base+k,base+128+k))
    assert len(pairs)==768 and sorted(v for p in pairs for v in p)==list(range(1536))
    assert all(a//256*128+a%128==idx and b==a+128 for idx,(a,b) in enumerate(pairs))
    lanes=waves*64
    acc=64*(1536//parts)//lanes
    return dict(passes=parts,lanes=lanes,int32_per_lane=acc,
                int32_bytes_live=acc*4*lanes,
                logical_handoff_saved_bytes=65536*768*2*2,
                weight_bytes_per_cta=1536*2048,
                input_bytes_per_cta=dict(staged=64*2048*parts,independent=64*2048*waves*parts),
                single_panel_read_bytes=128*1536*2048)


def parse(text,name):
    symbol,n,_,_=MODULES[name]
    rows=[]
    for e in text.split("; -- Begin function ")[1:]:
        key=e.splitlines()[0]
        if symbol not in key: continue
        stats={}
        for k in ("NumVgprs","NumSgprs","ScratchSize","LDSByteSize","Occupancy"):
            a=re.search(r";\s*"+k+r":\s*(\d+)",e)
            assert a,(name,k)
            stats[k]=int(a[1])
        stats.update(symbol=key.strip(),mmac=e.count("v_mmac_i32_16x16x32_i8"),
                     static_spills=e.count("Spill"),static_reloads=e.count("Reload"))
        rows.append(stats)
    assert len(rows)==n
    return rows


def compile_all():
    files=Path(__file__).resolve().parent
    def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    cc="/opt/dtk/bin/hipcc"
    res=dict(header=sha(files/"ffn_mmac.hip"),target="gfx936",programs={})
    with tempfile.TemporaryDirectory() as tmp:
        for name in MODULES:
            source=files/("ffn_"+name+".hip")
            asm=Path(tmp)/(name+".s")
            subprocess.run([cc,"--offload-arch=gfx936","-std=c++17","-O3","-ffp-contract=off",
                     "-fPIC","--cuda-device-only","-S",str(source),"-o",str(asm)],check=True)
            items=parse(asm.read_text(),name)
            res["programs"][name]=dict(model=owner(name),code=sha(source),kernels=items)
    return res


if __name__=="__main__":
    assert __debug__
    print(json.dumps(compile_all(),sort_keys=True))
