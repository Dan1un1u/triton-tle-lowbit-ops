"""Second-level drain study: combine the eight output transposes with DMAO.

No extra UniSRAM. Each output occupies 128*160*4=81920 bytes. The retired
FP16 V panel occupies 640*160*2=204800. Use the two disjoint planes only
after the first final mass_finished, retaining the final V operand in L1D.
"""
from argparse import ArgumentParser
from pathlib import Path

from drain_sources import SPLIT, DRAIN, replace, variant

JOIN = """        for (int worker=1; worker<=active_cores; ++worker) {
            wait(static_cast<Event>(30+worker));
        }"""
PIPE = """        for (int part=0; part<=query_parts; ++part) {
            if (part<query_parts) {
                wait(mass_finished);
                const int src=pv_numerator+part*pv_numerator_bytes;
                const int dst=output_scratch+(part%2)*pv_numerator_bytes;
                lock(reduce_engine);
                __builtin_xpu_rs_cfg(0,pv_width,rows,1);
                __builtin_xpu_rs_cfg(0,pv_width,0,3);
                __builtin_xpu2_rs_col(reinterpret_cast<void*>(dst),reinterpret_cast<const void*>(src),rows,2);
                unlock(reduce_engine);
            }
            if (part>0) {
                store_split_rows(numerator+(block+part-1)*rows*width,denominator+(block+part-1)*rows,
                                 output_scratch+((part-1)%2)*pv_numerator_bytes);
            }
            __builtin_xpu_xfence();
        }
""" + JOIN
SINK = """        for (int part=0;part<query_parts;++part) {
            wait(drain_ready);
            store_split_rows(numerator+(block+part)*rows*width,denominator+(block+part)*rows,
                             output_scratch+(part%2)*pv_numerator_bytes);
            if (part+2<query_parts) signal(drain_space);
        }
""" + JOIN
SOURCE = """        // Final v_ready has already been published. The first final
        // numerator has consumed that V, and later parts read L1D only.
        for (int part=0;part<query_parts;++part) {
            wait(mass_finished);
            if (part>=2) wait(drain_space);
            transpose_banks(output_scratch+(part%2)*pv_numerator_bytes,
                            pv_numerator+part*pv_numerator_bytes,pv_width,rows);
            signal(drain_ready);
        }
"""
ASSURE = """
static_assert(v_sram+2*pv_numerator_bytes<=pv_numerator,"second transpose crosses a numerator");
"""
CREDITS = """// Initial worker events are 24..30 and completion events 31..37.
// 6 is unused here. 7 belongs to scale_reusable only in PV_LOCAL mode.
constexpr Event drain_ready=static_cast<Event>(6);
constexpr Event drain_space=static_cast<Event>(7);
static_assert(!PV_LOCAL,"event conflict");
"""
FN = """        _global_ptr_ float* mass, int src) {
    transpose_banks(output_scratch,src,pv_width,rows);"""
SPLIT_FN = """        _global_ptr_ float* mass, int plane) {"""


def split_variant(s, mode):
    if mode not in ("pipe","split"):
        raise ValueError(mode)
    solo, pair = variant(s,"stream").split(SPLIT)
    pair = replace(pair,DRAIN,PIPE if mode=="pipe" else SINK)
    start=pair.index("__device__ inline void store_split_rows(")
    end=pair.index("__device__ inline void shuffle_compact(",start)
    copy=replace(pair[start:end],FN,SPLIT_FN)
    assert copy.count("output_scratch")==2
    pair=pair[:start]+ASSURE+(CREDITS if mode=="split" else "")+copy.replace("output_scratch","plane")+pair[end:]
    if mode=="split":
        mark="    } else if (role == 7) {"
        pair=replace(pair,mark,SOURCE+mark)
    return solo+SPLIT+pair


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("pipe","split"))
    p.add_argument("--root",type=Path,default=Path("src/lowbit_ops/backends/kunlun_p800/native"))
    o=p.parse_args()
    x=o.root/"p800_history_640_depth3.xpu"
    x.write_bytes(split_variant(x.read_text(),o.mode).encode())
