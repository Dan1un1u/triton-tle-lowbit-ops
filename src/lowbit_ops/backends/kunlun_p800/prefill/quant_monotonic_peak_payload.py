from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("quant_monotonic_peak.xpu")))
def encode_monotonic_peak(source, code, scale, rows, task, tile):
    ...
