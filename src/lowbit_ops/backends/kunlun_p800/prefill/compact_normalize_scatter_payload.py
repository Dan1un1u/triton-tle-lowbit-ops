from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("compact_normalize_scatter.xpu")))
def compact_normalize_scatter(source,mass,target,forward,block,group_rows,rows,is_inverse):
    ...
