"""Paired-role observation, never used by the production loader.

Only the paired kernel publishes clocks. Each role uses its own elapsed time,
avoiding a cross-processor timestamp assumption. Thread 0 fences the completion
waits; the separately replayed uninstrumented binary gives the timing control.
"""
from argparse import ArgumentParser
from pathlib import Path

from drain_sources import SPLIT, WAIT, DRAIN, replace

T = "unsigned long long"
ORDINARY = """        for (int part=0; part<query_parts; ++part) {
            wait(mass_finished);
            __builtin_xpu_xfence();
            ticks[part]=get_clock64();
        }
        for (int worker=1; worker<=active_cores; ++worker) {
            wait(static_cast<Event>(30+worker));
        }
        __builtin_xpu_xfence();
        for (int part=0; part<query_parts; ++part) {
            ticks[8+part]=get_clock64();
            store_split_rows(numerator+(block+part)*rows*width,denominator+(block+part)*rows,
                             pv_numerator+part*pv_numerator_bytes);
            ticks[16+part]=get_clock64();
        }"""
STREAM = """        for (int part=0; part<query_parts; ++part) {
            wait(mass_finished);
            __builtin_xpu_xfence();
            ticks[part]=get_clock64();
            ticks[8+part]=get_clock64();
            store_split_rows(numerator+(block+part)*rows*width,denominator+(block+part)*rows,
                             pv_numerator+part*pv_numerator_bytes);
            ticks[16+part]=get_clock64();
        }
        for (int worker=1; worker<=active_cores; ++worker) {
            wait(static_cast<Event>(30+worker));
        }"""
PUBLISH = """
        __builtin_xpu_xfence();
        ticks[24]=get_clock64();
        LM2GM(ticks,trace,25*sizeof(unsigned long long));
        mfence_lm_gm();"""


def generate(src):
    solo, pair = src.split(SPLIT)
    pair = replace(pair, "value_factor, int task) {",
                   "value_factor, int task, _global_ptr_ " + T + "* trace) {\n    " + T + " ticks[25];")
    if WAIT in pair:
        pair = replace(pair, WAIT, ORDINARY + PUBLISH)
    if DRAIN in pair:
        pair = replace(pair, DRAIN, STREAM + PUBLISH)
    assert PUBLISH in pair
    pair = replace(pair, "            }\n        }\n\n    } else if (role == 5) {",
        """            }
        }
        LM2GM(ticks,trace+25,8*sizeof(unsigned long long));
        mfence_lm_gm();

    } else if (role == 5) {""")
    pair = replace(pair, "                for(int p=0;p<PV_BURST_PARTS;++p) signal(mass_finished);",
        """                static_assert(PV_BURST_PARTS==1, "one ticket per PV");
                ticks[part]=get_clock64();
                signal(mass_finished);""")
    pair = replace(pair, "__global__ void p800_history_640_depth3(", "__global__ void p800_pv_drain_clock(")
    pair = replace(pair, "value_factor) {\n    const int wave_index",
                   "value_factor, _global_ptr_ " + T + "* dest) {\n    const int wave_index")
    pair = replace(pair, "value_factor, ~task);", "value_factor, ~task, dest+wave_index*40);")
    return solo + SPLIT + pair


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path)
    a = cli.parse_args().trial
    out = generate((a/"p800_history_640_depth3.xpu").read_text())
    (a/"p800_pv_drain_clock.xpu").write_bytes(out.encode())
