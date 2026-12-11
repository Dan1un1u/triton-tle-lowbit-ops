from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("query_scale_raw.xpu")))
def prepare_qscale_head_major(source, target, factor, program, tokens, groups):
    ...
