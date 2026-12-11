import torch
import triton
import triton.language as tl
from triton.experimental import tle

from . import mixed_route_entries
from . import route_extents_sorted_entries as entries
from .mixed_route_plan import _mixed_m_route_plan


@triton.jit
def _route_extents_sorted(sorted_ids, prefix, sizes, SIZE:tl.constexpr, PANEL:tl.constexpr):
    args = (sorted_ids,prefix,sizes,tl.full((),SIZE,tl.int32))
    if PANEL == 256:
        tle.raw.call(entries.route_extents_sorted_256, args)
    elif PANEL == 512:
        tle.raw.call(entries.route_extents_sorted_512, args)
    else:
        tle.raw.call(entries.route_extents_sorted_1024, args)


def plan_routes_from_sorted(sorted_ids, order, panel, *, return_prefix=False):
    prefix=torch.empty((3,128),device=order.device,dtype=torch.int32)
    sizes=torch.empty(2,device=order.device,dtype=torch.int32)
    _route_extents_sorted[(1,)](sorted_ids,prefix,sizes,order.numel(),panel)
    full, short=sizes.cpu().tolist()
    if not 0<=full<=order.numel()//128+127 or not 0<=short<=128:
        raise ValueError(f"Invalid expert extents {full,short}")
    tokens=torch.empty(full*128+short*64,dtype=torch.int64,device=order.device)
    owners=torch.empty(full+short,dtype=torch.int32,device=order.device)
    restore=torch.empty(order.numel(),dtype=torch.int32,device=order.device)
    _mixed_m_route_plan[(triton.cdiv(full+short,32),)](
        prefix,order,tokens,owners,restore,full,short,order.numel(),32)
    plan = (tokens, owners[:full], owners[full:], restore)
    return (*plan, prefix) if return_prefix else plan


@triton.jit
def _route_plan_bounded(prefix, order, tokens, restore,
                        ROUTES: tl.constexpr, TASK: tl.constexpr, CAPACITY: tl.constexpr):
    tle.raw.call(mixed_route_entries.mixed_route_plan_bounded, (
        prefix, order, tokens, restore, tl.program_id(0),
        tl.full((), ROUTES, tl.int32), tl.full((), TASK, tl.int32), tl.full((), CAPACITY, tl.int32),
    ))


def bounded_routes_from_sorted(sorted_ids, order, panel=512):
    # Each expert's padding is at most 63 rows. Each short tile adds 64
    # to the numerator when deriving the upper bound on the number of tasks.
    routes = order.numel()
    experts = 128
    capacity = ((routes + experts * 63) // 64) * 64
    max_tiles = (capacity + experts * 64) // 128
    prefix = torch.empty((3, experts), device=order.device, dtype=torch.int32)
    sizes = torch.empty(2, device=order.device, dtype=torch.int32)
    tokens = torch.empty(capacity, dtype=torch.int64, device=order.device)
    restore = torch.empty(routes, dtype=torch.int32, device=order.device)
    _route_extents_sorted[(1,)](sorted_ids, prefix, sizes, routes, panel)
    _route_plan_bounded[(triton.cdiv(max_tiles, 32),)](
        prefix, order, tokens, restore, routes, 32, capacity, enable_fp_fusion=False)
    return tokens, restore, prefix, sizes
