"""Generate a diagnostic sibling with controlled *positive* credit delay.

No operations are elided. Every role issues exactly the original commands.
For roles 1/2/6 a token releases one K640 tile; in 3/4/5/7 it releases a
128-row slice. Delay on role 0 is charged only on converted panels.
Do not infer an achievable speedup by subtracting a perturbed duration.
"""
from pathlib import Path
import argparse
import re


def edit(src,token,repl,count=2):
    assert src.count(token)==count,(token,src.count(token))
    return src.replace(token,repl)


def generate(d):
    cfg=(d/"p800_pv_config.hpp").read_text()
    for flag,num in (("MODE",3),("BURST",3),("MAC_LEAD",0),("BURST_PARTS",1),("LOCAL",0),("PAIRED_SHUFFLE",0)):
        assert f"#define PV_{flag} {num}\n" in cfg
    code=(d/"p800_history_640_depth3.xpu").read_text()
    h=(d/"p800_pv_pipeline.hpp").read_text()
    code=edit(code,"namespace single {",'''
__device__ inline void extra_cost(int ticks) {
    if (ticks<=0) return;
    const unsigned long long t=get_clock64();
    while (get_clock64()-t<static_cast<unsigned>(ticks)) {}
}
namespace single {''',1)
    # The production launcher sets tile_limit=0. In this diagnostic only,
    # pass role and cost through the unused tile-limit field.
    code=edit(code,"if (tile_limit > 0 && tile_limit < tiles) tiles = tile_limit;",
        "const int gap=((tile_limit>>16)==role) ? (tile_limit&65535):0;")
    for f in ["issue_score","stream_codes","stage_v"]:
        code,n=re.subn(r"(\n +)"+f+r"\(",r"\g<1>"+f+"(gap,",code)
        assert n>=2
    code=edit(code,"inline void issue_score(","inline void issue_score(int gap,")
    h=edit(h,"inline void stream_codes(","inline void stream_codes(int gap,",1)
    h=edit(h,"inline void stage_v(","inline void stage_v(int gap,",1)
    h=edit(h,"signal(code_ready);","extra_cost(gap/2); signal(code_ready);",1)
    h=edit(h,"    signal(v_ready);\n}","    extra_cost(gap*query_parts); signal(v_ready);\n}",1)
    code=edit(code,"signal(k_loaded);","extra_cost(gap*query_parts); signal(k_loaded);")
    code=edit(code,"signal(compact_scale_ready);","extra_cost(gap*query_parts); signal(compact_scale_ready);")
    code=edit(code,"signal(qk_done);","extra_cost(gap); signal(qk_done);")
    code=edit(code,"if (part+PV_BURST_PARTS==query_parts) signal(v_space);",
              "extra_cost(gap); if (part+PV_BURST_PARTS==query_parts) signal(v_space);")
    code=edit(code,"signal(to_dma ? ew_to_dma : exp_done);","extra_cost(gap); signal(to_dma ? ew_to_dma : exp_done);")
    if "PV_RETURN_SCORES" in cfg:
        # The retired-score event can now be issued by the DMAO role.
        # Perturb the role actually timed here (DS), not both unconditionally.
        code=edit(code,"                signal(score_space);",
                       "                { extra_cost(gap); signal(score_space); }")
    else:
        code=edit(code,"            signal(score_space);","            extra_cost(gap); signal(score_space);")
    code=edit(code,'#include "p800_pv_pipeline.hpp"',h)
    code=edit(code,'__global__ void p800_history_640_depth3(','__global__ void p800_credit_probe(',1)
    return code


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",type=Path)
    t=ap.parse_args().stage
    (t/"p800_credit_probe.xpu").write_text(generate(t))
