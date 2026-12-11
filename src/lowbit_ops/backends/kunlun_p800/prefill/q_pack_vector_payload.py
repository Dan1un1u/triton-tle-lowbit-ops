from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("quantize_query_vector_raw.xpu")))
def quantize_query_vector_pack(source,codes,scales,program,tile):
    ...
