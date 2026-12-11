"""Device functions for same-contract SwiGLU encoding traffic controls."""
from pathlib import Path
from triton.experimental import tle

source = str(Path(__file__).with_name("quant_monotonic_batches.xpu"))


@tle.raw.dialect("xpu3", file=source)
def encode_prefetched_rows(source, output, scale, rows, task, tile):
    ...


@tle.raw.dialect("xpu3", file=source)
def encode_row_pairs(source, output, scale, rows, task, tile):
    ...
