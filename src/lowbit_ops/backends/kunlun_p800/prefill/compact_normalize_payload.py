from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("compact_normalize_raw.xpu")))
def compact_normalize_raw(source,mass,target,block,group_rows,rows,is_inverse):
    ...
