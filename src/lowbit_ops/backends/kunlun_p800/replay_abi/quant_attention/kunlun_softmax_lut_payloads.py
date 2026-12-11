from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("kunlun_softmax_lut.xpu")))
def lut_masses(codes, table, inverse, masses, out, task, segment, rows, tile):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("kunlun_softmax_lut.xpu")))
def lut_probability(codes, table, inverse, masses, out, task, segment, rows, tile):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("kunlun_softmax_lut.xpu")))
def exp_lut_rows(steps, peaks, table, task, rows, tile):
    ...
