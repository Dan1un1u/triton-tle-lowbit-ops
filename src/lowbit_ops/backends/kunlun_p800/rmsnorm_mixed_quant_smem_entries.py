from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("rmsnorm_mixed_quant_smem.xpu")))
def rmsnorm_mixed_quant_smem(x, r, w, y, z, rstd, q, scale, task, rows, tile, eps, record_rstd):
    ...
