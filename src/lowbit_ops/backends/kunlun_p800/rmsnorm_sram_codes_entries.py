from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("rmsnorm_sram_codes.xpu")))
def p800_norm_encode_to_shared(x, r, w, y, z, rstd, q, scale, task, rows, tile, eps, record):
    ...
