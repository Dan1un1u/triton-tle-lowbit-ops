from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("row_local.xpu")))
def row_local(values,codes,scales,task,rows,tile):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("row_interleaved.xpu")))
def row_interleaved(values,codes,scales,task,rows,tile):
    ...
