from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("pv_merge_partial.xpu")))
def pv_merge_partial(num, weights, out, lane, tile, head, block, group, splits, rows):
    ...
