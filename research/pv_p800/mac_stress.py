"""Probe marginal QK, FP16 PV and S8 PV work in the real K640 schedule.

Add MAC instructions INSIDE the current lock; never add a second V/P load.
Repeat QK as overwrite, before its ready event. Reuse the dual-layout
experiment's single-buffered K scale handoff, reserving the other 80 KiB
for the PV shadow plane. Both halves are initialized in every arm including
control. Duplicate PV MACs cover history only. No additional external buffer
is read or written. Compare control with production to quantify perturbation.
This is an intervention, not engine occupancy.
"""
import argparse
from pathlib import Path
import re
from clock_build import replace


def build(root):
    s=(root/"p800_history_640_depth3.xpu").read_text()
    pipe=(root/"p800_pv_pipeline.hpp").read_text()
    cfg=(root/"p800_pv_config.hpp").read_text()
    for name,n in dict(PV_BURST=3,PV_LOCAL=0,PV_BURST_PARTS=1,PV_MAC_LEAD=0,
                        PV_MODE=3,PV_RETURN_SCORES=1).items():
        assert re.search(r"^#define "+name+" "+str(n)+r"\s*$",cfg,re.M),name
    # Do not borrow output_scratch. Paired stripes alias that scratch
    # with a LIVE score buffer. Keep the DMAO P ring unchanged.
    s=replace(s,'PV_LOCAL && PV_DUAL_COST<4','true',8)
    s=replace(s,'#include "p800_pv_pipeline.hpp"',pipe)
    s=replace(s,"__global__ void p800_history_640_depth3(","__global__ void p800_mac_stress(",1)
    s=replace(s,"if (tile_limit > 0 && tile_limit < tiles) tiles = tile_limit;",
        """const int challenge=tile_limit;
    static_assert(query_parts==4||query_parts==8,"unknown geometry");
    static_assert(k_scale_bytes==pv_numerator_bytes,"temporary needs a complete scale plane");
    static_assert(k_scale_base+2*k_scale_bytes==v_sram,"temporary aliases V");""")
    s=replace(s,"inline void qk_compact(","inline void qk_compact(int extra,")
    s=replace(s,"inline void issue_score(","inline void issue_score(int challenge,")
    s=replace(s,"qk_compact(score_address(step)","qk_compact(challenge&3,score_address(step)")
    s=replace(s,"issue_score(step,key_length","issue_score(challenge,step,key_length")
    s=replace(s,"issue_score(ahead,key_length","issue_score(challenge,ahead,key_length")
    s,n=re.subn(r"( {8}__builtin_xpu_mm\(reinterpret_cast<void\*>\(dst\+col\*keys\*sizeof\(uint16_t\)\),[^;]+,44\);)",
        r"        for(int mrep=0; mrep<=extra; ++mrep)\n        \1",s)
    assert n==2,n
    s=replace(s,"inline void pv_burst(","inline void pv_burst(int challenge,int history,")
    s=replace(s,"pv_burst(pv_numerator+","pv_burst(challenge,history_tiles,pv_numerator+")
    s=replace(s,"// A protected initial FP panel is mandatory.", """
            auto* const aux=reinterpret_cast<void*>(k_scale_base+k_scale_bytes+h*64*pv_width*sizeof(float));
            for(int mrep=0;mrep<((challenge>>4)&3);++mrep)
                __builtin_xpu_mm_acc(aux,v,p,12);""")
    s=replace(s,"if (step>=query_parts) __builtin_xpu_mm_acc(c,v,p,5);","""
            if (step/query_parts<history) {
                auto* const aux=reinterpret_cast<void*>(k_scale_base+k_scale_bytes+h*64*pv_width*sizeof(float));
                if (step==0) __builtin_xpu_mm(aux,v,p,5);
                for(int mrep=0;mrep<((challenge>>2)&3);++mrep)
                    __builtin_xpu_mm_acc(aux,v,p,5);
            }
            if (step>=query_parts) __builtin_xpu_mm_acc(c,v,p,5);""")
    (root/"p800_mac_stress.xpu").write_text(s)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    build(p.parse_args().root)
