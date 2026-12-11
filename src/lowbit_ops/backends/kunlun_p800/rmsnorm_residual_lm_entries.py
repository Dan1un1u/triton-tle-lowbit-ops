from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("p800_norm_residual_lm.xpu")))
def p800_add_norm_quant_residual_lm(x, r, w, y, z, rstd, q, scale, task, rows, tile, eps, record):
    ...
