from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("sweep_regions.xpu")))
def sweep_regions(maximum,ordered,inverse,block,bins,n):
    ...
