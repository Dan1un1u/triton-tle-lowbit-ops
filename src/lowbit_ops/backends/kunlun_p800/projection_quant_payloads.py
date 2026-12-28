from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("projection_quant_vector.xpu")))
def encode_o_vector_div(source, codes, scales, task, rows, tile):
    ...


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("projection_quant_vector.xpu")))
def encode_o_vector_inv(source, codes, scales, task, rows, tile):
    ...


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("projection_o_cache.xpu")))
def row_interleaved(source, codes, scales, task, rows, tile):
    ...
