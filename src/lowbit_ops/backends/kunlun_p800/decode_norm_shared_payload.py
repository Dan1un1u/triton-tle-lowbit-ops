from pathlib import Path

from triton.experimental import tle

SOURCE = str(Path(__file__).with_name("decode_norm_shared.xpu"))

@tle.raw.dialect("xpu3", file=SOURCE)
def normalize_sm8(stats, weights, task):
    ...
