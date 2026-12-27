"""Opt-in bridge symbols appended by select_plan.py. No effect on dense runs."""
from pathlib import Path
import triton
import triton.language as tl
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("decode_pair_fp16_bridge_variants.xpu")))
def bridge_live_first(scores,qs,ks,vs,counts,ready,stats,masses,task,tile,scale,stride):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("decode_pair_fp16_bridge_variants.xpu")))
def bridge_live_mapped(scores,qs,ks,vs,counts,ready,stats,masses,task,tile,scale,stride):
    ...
