from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("pv_finish.xpu")))
def finish_pv_trial(source,mass,target,forward,block,group_rows,rows,spec):
    ...
