from pathlib import Path
from triton.experimental import tle

@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("decode_pair_fp16_bridge_raw.xpu")))
def decode_pair_fp16_bridge_raw(scores,qs,ks,vs,counts,ready,peaks,masses,task,tile,scale,stride):
    ...

_VARIANTS = str(Path(__file__).with_name("decode_pair_fp16_bridge_variants.xpu"))

@tle.raw.dialect("xpu3", file=_VARIANTS)
def decode_pair_fp16_bridge_group8_page(scores, qs, ks, vs, counts, ready, peaks, masses, task, tile, scale, stride):
    ...


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("decode_pair_fp16_bridge_variants.xpu")))
def decode_pair_fp16_bridge_group8_stats(scores, qs, ks, vs, counts, ready, peaks, masses, task, tile, scale, stride):
    ...
