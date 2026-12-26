"""Research only. Create a native K640 build reading the extra, explicit byte packet.

Apply on a NEW private source checkout before prepare. Its extra data contract
is for packed_test.py only. Never use this binary with the vLLM or tail consumer.
"""
import argparse
from pathlib import Path
import re


def once(s,a,b,n):
    assert s.count(a)==n,(a,n)
    return s.replace(a,b)


def generate(path:Path):
    kernel=path/"p800_history_640_depth3.xpu"
    pipeline=path/"p800_pv_pipeline.hpp"
    cfg=(path/"p800_pv_config.hpp").read_text()
    define=lambda k:int(re.search("^#define "+k+r" (\d+)$",cfg,re.M)[1])
    assert define("PV_FIRST")==1 and define("PV_POLICY")>0 and 0<define("PV_COUNT")<=16
    x=once(kernel.read_text(),"            stage_v(source,live,interior(tile,end_int)",
        """            if (interior(tile,end_int))
                source=reinterpret_cast<_global_ptr_ const uint16_t*>(value_factor+32)
                       +(head*PV_COUNT+tile-1)*keys*pv_width/2;
            stage_v(source,live,interior(tile,end_int)""",2)
    pipe=pipeline.read_text()
    prefix=pipe.index("        const uint64_t src=reinterpret_cast<uint64_t>(v);")
    tail=pipe.index("        wait(v_space);",prefix)
    pipe=pipe[:prefix]+"""        dma_rect(load_engine,v_sram,reinterpret_cast<uint64_t>(v),pv_width,live,4);
        __builtin_xpu_xfence();
"""+pipe[tail:]
    kernel.write_bytes(x.encode())
    pipeline.write_bytes(pipe.encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("private_copy",type=Path)
    args=p.parse_args()
    generate(args.private_copy)
