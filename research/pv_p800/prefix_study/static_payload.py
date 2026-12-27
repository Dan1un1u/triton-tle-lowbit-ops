from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("static64_order.xpu")))
def order64(maxima,forward,inverse,block,bins):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("static64_check.xpu")))
def check64(mass,forward,peak,parts,low,block):
    ...
