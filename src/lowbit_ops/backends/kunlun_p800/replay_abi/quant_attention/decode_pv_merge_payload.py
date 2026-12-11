from pathlib import Path
from triton.experimental import tle

@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("reduce_decode_parts_raw.xpu")))
def reduce_decode_parts_raw(partial, output, task, rows_per_task):
    ...
