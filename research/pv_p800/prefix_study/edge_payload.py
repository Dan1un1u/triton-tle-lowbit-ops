from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("stream_q4.xpu")))
def stream_q4(source,codes,scales,program,tile):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("stream_q8.xpu")))
def stream_q8(source,codes,scales,program,tile):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("stream_o4.xpu")))
def stream_o4(source,mass,target,forward,program,tile,rows,inverse):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("stream_o8.xpu")))
def stream_o8(source,mass,target,forward,program,tile,rows,inverse):
    ...
