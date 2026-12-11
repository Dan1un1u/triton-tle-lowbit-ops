from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("cohort_bucket.xpu")))
def bucket_order_regions(maxima, order, inverse, block, bin_count):
    ...


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("cohort_vector.xpu")))
def vector_order_regions(maxima, order, inverse, block, bin_count):
    ...
