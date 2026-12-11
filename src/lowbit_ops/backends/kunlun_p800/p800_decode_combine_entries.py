from pathlib import Path

from triton.experimental import tle


_SOURCE = str(Path(__file__).with_name("p800_decode_combine_native.xpu"))


@tle.raw.dialect("xpu3", file=_SOURCE)
def decode_panel_64(down, weights, output, task):
    ...


@tle.raw.dialect("xpu3", file=_SOURCE)
def decode_panel_128(down, weights, output, task):
    ...
