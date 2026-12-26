"""Instrument a sibling binary from the staged original, never a timing candidate.

Each phase is a local issue/wait range on one physical role. Some SDNN
commands return before their payload drains. Do not equate these ranges
with true engine-active time or with critical-path contributions.
"""
import argparse
from pathlib import Path
import re


def replace(src, orig, new, count=2):
    assert src.count(orig)==count, (orig,src.count(orig),count)
    return src.replace(orig,new)


def generate(path,drain=False):
    src=(path/"p800_history_640_depth3.xpu").read_text()
    pipeline=(path/"p800_pv_pipeline.hpp").read_text()
    src=replace(src,'#include "p800_pv_pipeline.hpp"',pipeline)
    src=replace(src,'namespace single {', r'''
using ClockCount = unsigned long long;
#define TRACK(index, body) do { const auto mark=get_clock64(); body; ticks[index]+=get_clock64()-mark; } while(0)
__device__ inline void publish_clocks(ClockCount *ticks, _global_ptr_ ClockCount *counters,
                                      ClockCount start,int role,int steps) {
    ticks[10]=get_clock64()-start;
    ticks[11]=steps;
    LM2GM(ticks,counters+role*12,12*sizeof(ClockCount));
    mfence_lm_gm();
}
namespace single {''',1)
    src=replace(src,'value_factor, int task) {',
                'value_factor, int task, _global_ptr_ ClockCount* counters) {')
    src=replace(src,'const int role = core_id();','''const int role = core_id();
    ClockCount ticks[12]={};
    const auto born=get_clock64();''')
    src=replace(src,'    signal(end_role);','''    publish_clocks(ticks,counters,born,role,query_parts*tiles);
    signal(end_role);''')
    src=replace(src,'        return;\n    }\n\n    wait(start_role);',
                '''        publish_clocks(ticks,counters,born,role,query_parts*tiles);
        return;
    }

    TRACK(9,wait(start_role));''')
    src=replace(src,'__global__ void p800_history_640_depth3(', '__global__ void p800_pv_clocked(',1)
    src=replace(src,'value_factor) {\n    const int wave_index',
                'value_factor, _global_ptr_ ClockCount* counters) {\n    const int wave_index',1)
    for index in ['task','~task']:
        src=replace(src,'value_factor, '+index+');',
                    'value_factor, '+index+',counters+wave_index*96);',1)
    if "#if PV_MAC_LEAD" in src:
        config=(path/"p800_pv_config.hpp").read_text()
        assert "#define PV_MAC_LEAD 0" in config, "Use XProfiler for single-issuer campaigns"
        src=re.sub(r"#if PV_MAC_LEAD\n.*?\n#endif","",src,flags=re.S)
    functions=["issue_score","stream_codes","stage_p","stage_v"]
    burst="inline void pv_burst(" in pipeline
    local="constexpr int dual_value_base" in pipeline
    if burst:
        assert "#define PV_PAIRED_SHUFFLE 0" in (path/"p800_pv_config.hpp").read_text()
        functions.append("pv_burst")
    for func in functions:
        src=replace(src,"inline void "+func+"(","inline void "+func+"(ClockCount* ticks,")
        src,n=re.subn(r"(\n +)"+func+r"\(",r"\g<1>"+func+"(ticks,",src)
        assert n==2,func

    def track(section,idx,pattern,n=1):
        section,found=re.subn(pattern, lambda m:f"TRACK({idx}, {m[0][:-1]});",section,flags=re.S)
        assert found==n,(idx,pattern,found)
        return section

    def block(s,begin,end,spec):
        pos=0
        for _ in range(2):
            st=s.index(begin,pos)
            ed=s.index(end,st)
            piece=s[st:ed]
            for item in spec:
                piece=track(piece,*item)
            s=s[:st]+piece+s[ed:]
            pos=st+len(piece)
        return s

    src=block(src,"inline void issue_score(","inline float read_value_factor",[
        (0,r"wait\(k_packed\);"),(1,r"wait\(score_space\);"),
        (2,r"qk_compact\([^;]+;\s*__builtin_xpu_xfence\(\);")])
    src=block(src,"inline void stream_codes(","inline void stage_v(",[
        (0,r"wait\(ew_to_dma\);"),(1,r"wait\(code_space\);",3),
        (2,r"encode_p\([^;]+;"),(3,r"wait\(cast_start\);")])
    src=block(src,"inline void stage_v(","inline void stage_p(",[
        (0,r"wait\(v_space\);",5 if local else 4),(1,r"load_pv_tile\([^;]+;",2 if local else 1),
        (2,r"pack_pv_tile\([^;]+;",2 if local else 1),(3,r"lock\(load_engine\);.*?__builtin_xpu_xfence\(\);"),
        (4,r"pack_byte\([^;]+;"),(5,r"wait\(code_retired\);")])
    src=block(src,"inline void stage_p(","inline void pv_step(",[
        (0,r"wait\(code_ready\);"),(1,r"wait\(p_space\);"),
        (2,r"shuffle_compact\([^;]+;"),(3,r"pack_byte\([^;]+;")])
    if burst:
        src=block(src,"inline void pv_burst(","inline void paired_shuffle(",[
            (0,r"wait\(p_ready\);",1 if "n=2*PV_BURST_PARTS" in pipeline else 2),(1,r"wait\(v_ready\);"),
            (2,r"lock\(matrix_engine\);.*?__builtin_xpu_xfence\(\);",2 if local else 1)])
    src=block(src,"if (role == 1) {","} else if (role == 2)",[
        (0,r"wait\(k_space\);"),(1,r"wait\(factor_load_space\);"),
        (2,r"dma_rect\(load_engine,k_input,[^;]+;"),
        (3,r"dma_rect\(load_engine,compact_scale_base[^;]+;\s*__builtin_xpu_xfence\(\);")])
    src=block(src,"} else if (role == 2)","} else if (role == 3)",[
        (0,r"wait\(k_loaded\);"),(1,r"wait\(k_operand_space\);"),
        (2,r"pack_int8\([^;]+;\s*__builtin_xpu_xfence\(\);"),
        (3,r"expand_compact_k_scale\([^;]+;")]+([(4,r"wait\(scale_reusable\);")] if local else []))
    src=block(src,"} else if (role == 4)","} else if (role == 5)",[
        (0,r"wait\(p_ready\);"),(1,r"wait\(v_ready\);"),(2,r"pv_step\([^;]+;")])
    src=block(src,"} else if (role == 5)","} else if (role == 6)",[
        (0,r"wait\(qk_done\);"),(1,r"wait\(compact_scale_ready\);"),
        (2,r"prob_compact\([^;]+;"),(3,r"compact_mask\([^;]+;")])
    src=block(src,"} else if (role == 7)","publish_clocks(ticks,counters",[
        (4,r"wait\(exp_done\);")]+([
          (0,r"wait\(code_ready\);"),(1,r"wait\(p_space\);"),
          (2,r"shuffle_compact\([^;]+;"),(3,r"pack_byte\([^;]+;")] if local else []))
    if drain:
        # XWAIT can enqueue an event dependency without retiring it. Force
        # the local completion point and quantify the perturbation explicitly.
        src,changed=re.subn(r"(TRACK\(\d+,\s*wait\(\w+\))\);",r"\1; __builtin_xpu_xfence());",src)
        assert changed>=30,changed
    return src


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--drain",action="store_true")
    args=p.parse_args()
    (args.root/"p800_pv_clocked.xpu").write_text(generate(args.root,args.drain))
