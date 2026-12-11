from pathlib import Path

from triton.experimental import tle


_SOURCE = str(Path(__file__).with_name("mixed_route_plan.xpu"))


@tle.raw.dialect("xpu3", file=_SOURCE)
def mixed_route_extents(counts, prefix, sizes):
    ...


@tle.raw.dialect("xpu3", file=_SOURCE)
def mixed_route_plan(prefix, order, tokens, owners, restore, task, main,
                     short, routes, tiles_per_task):
    ...



@tle.raw.dialect("xpu3", file=_SOURCE)
def mixed_route_plan_bounded(prefix, order, tokens, restore, task, routes, tiles_per_task, row_capacity):
    ...
