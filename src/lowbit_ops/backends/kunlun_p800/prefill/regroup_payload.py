from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("prefix_regroup.xpu")))
def prefix_regroup(ordered,steps,bounds,qid,steps_out,bounds_out,position,block,work):
    ...
