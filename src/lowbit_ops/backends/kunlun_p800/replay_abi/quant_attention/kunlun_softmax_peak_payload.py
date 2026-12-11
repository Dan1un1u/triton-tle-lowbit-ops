from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("kunlun_softmax_peak.xpu")))
def int8_softmax_row_peak(codes, scales, peaks, task, rows, tile):
    ...
