from pathlib import Path
from triton.experimental import tle

SOURCE = str(Path(__file__).with_name("route_extents_sorted.xpu"))

@tle.raw.dialect("xpu3", file=SOURCE)
def route_extents_sorted_256(sorted_ids, prefix, sizes, routes):
    ...

@tle.raw.dialect("xpu3", file=SOURCE)
def route_extents_sorted_512(sorted_ids, prefix, sizes, routes):
    ...

@tle.raw.dialect("xpu3", file=SOURCE)
def route_extents_sorted_1024(sorted_ids, prefix, sizes, routes):
    ...

