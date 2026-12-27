from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("sweep_guard.xpu")))
def sweep_guard(mass,forward,peak,parts,low,group,tasks):
    ...
