"""Change just the paired K640 epilogue on an isolated, clean source copy.

Every final PV depends on the final V panel's DS fence and therefore the
retirement of V staging in UniSRAM. No causal panel can enter byte mode.
In stream mode, consume the existing FIFO completion credits immediately.
The solo kernel has a separate scratch plane and already streams.
"""
from argparse import ArgumentParser
from pathlib import Path
from hashlib import sha256

SPLIT = "namespace paired {"
SCRATCH = "constexpr int output_scratch=score_buffer;"
ALIAS = """// Role 6 staged the last V panel in L1D and fenced DS before v_ready.
// The first final mass_finished proves the scratch lifetime has ended.
// MAC reads V from L1D, and each completed part owns distinct numerator rows.
static_assert(slots==2 && PV_MODE==3 && !PV_LOCAL && !PV_INLINE_P && PV_BURST==3 &&
              PV_BURST_PARTS==1 && !PV_MAC_LEAD && query_parts==8, "unexpected drain pipeline");
static_assert(v_sram+pv_numerator_bytes<=pv_numerator, "scratch aliases a numerator");
constexpr int output_scratch=v_sram;"""
WAIT = """        for (int part=0; part<query_parts; ++part) wait(mass_finished);
        for (int worker=1; worker<=active_cores; ++worker) {
            wait(static_cast<Event>(30+worker));
        }
        for (int part=0; part<query_parts; ++part) {
            store_split_rows(numerator+(block+part)*rows*width,denominator+(block+part)*rows,
                             pv_numerator+part*pv_numerator_bytes);
        }"""
DRAIN = """        for (int part=0; part<query_parts; ++part) {
            wait(mass_finished);
            store_split_rows(numerator+(block+part)*rows*width,denominator+(block+part)*rows,
                             pv_numerator+part*pv_numerator_bytes);
        }
        for (int worker=1; worker<=active_cores; ++worker) {
            wait(static_cast<Event>(30+worker));
        }"""


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError("Unexpected paired K640 source")
    return text.replace(old,new)


def variant(text, mode):
    if "#if PV_DRAIN" in text:
        # Accept this branch's conditional version as well as the first
        # pinned source. Emit unconditional code for the diagnostic.
        text = replace(text, "#if PV_DRAIN\n"+ALIAS+"\n#else\n"+SCRATCH+"\n#endif", SCRATCH)
        text = replace(text, "#if PV_DRAIN == 2\n"+DRAIN+"\n#else\n"+WAIT+"\n#endif", WAIT)
    if mode == "ordinary":
        return text
    if mode not in ("alias", "stream"):
        raise ValueError("Unknown drain mode")
    solo, paired = text.split(SPLIT)
    paired = replace(paired, SCRATCH, ALIAS)
    if mode == "stream":
        paired = replace(paired, WAIT, DRAIN)
    return solo + SPLIT + paired


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("ordinary","alias","stream"))
    parser.add_argument("--root", type=Path, default=Path("src/lowbit_ops/backends/kunlun_p800/native"))
    args = parser.parse_args()
    p = args.root / "p800_history_640_depth3.xpu"
    s = variant(p.read_text(), args.mode)
    if s != p.read_text():
        p.write_bytes(s.encode())
    print(args.mode, sha256(p.read_bytes()).hexdigest())
