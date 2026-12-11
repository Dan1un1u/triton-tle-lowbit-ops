from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("stage_certified_v_tle.xpu")))
def stage_certified_v_tle(source, history, causal, active, padded, start, program, tile):
    ...
