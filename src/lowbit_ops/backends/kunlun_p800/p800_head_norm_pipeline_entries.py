from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("p800_head_norm_pipeline.xpu")))
def prefill_head_prefetch(x, gamma, out, task, rows, tile, stride, heads, panel, eps):
    ...
