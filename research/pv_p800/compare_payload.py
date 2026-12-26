from pathlib import Path
from triton.experimental import tle

@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("pv_compare_device.xpu")))
def pv_compare_inner(a,b,c,j,is_qk):
    ...
