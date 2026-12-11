from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("decode_norm_split16.xpu")))
def decode_norm_split16(x, residual, gamma, y, z, q, scale, rstd, eps, add, record):
    ...
