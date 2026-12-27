"""Count static instructions in XPU3 cache files for the Decode probes.

Each record describes one compilation, not a timed launch. A loop's body
contributes only once to these counts. The cache may contain several special-
izations of a kernel with the same name, so publish every distinct binary.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from hashlib import sha256
from pathlib import Path
import re

KERNELS=("qk_reuse_query_staged","qk_pages","qk_static","pv_one_launch","pv_live",
         "active_groups","active_words","encode_groups","live_bridge","bridge","_count_native")
OPS=("mm_cfg","mm","dma_run","dma_cfg","xsignal","xwait","xfence","mfence","xflush",
     "lock","unlock","sync_group","div.s","load_param_i","core_id")


def record(path):
    raw=path.with_suffix(".asm").read_bytes()
    asm=raw.decode()
    code=path.with_suffix(".xpubin").read_bytes()
    assert raw and code
    meta=json.loads(path.read_bytes())
    assert meta["arch"]==3
    counter=Counter(x.strip().split()[0] for x in asm.splitlines() if re.match(r"^\s+\w+",x))
    params={k:meta[k] for k in ("arch","grid","cluster_num","core_num","num_stages")}
    return dict(kernel=path.stem,sha=sha256(code).hexdigest(),asm=sha256(raw).hexdigest(),
                bytes=len(code),parameters=params,instructions={k:counter[k] for k in OPS},
                ir_bytes={k:path.with_suffix("."+k).stat().st_size
                          for k in ("ttir","ttxir","llir") if path.with_suffix("."+k).exists()})


def scan(cache):
    sources={}
    for k in KERNELS:
        for f in cache.rglob(k+".json"):
            if not f.with_suffix(".asm").is_file():
                continue
            r=record(f)
            sources[r["sha"],str(r["parameters"])]=r
    assert sources
    return sorted(sources.values(),key=lambda x:(x["kernel"],x["sha"],str(x["parameters"])))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("output",type=Path)
    opt=parser.parse_args()
    assert __debug__
    data=scan(opt.cache)
    print("compilations",len(data),dict(Counter(x["kernel"] for x in data)))
    opt.output.write_bytes((json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode())
