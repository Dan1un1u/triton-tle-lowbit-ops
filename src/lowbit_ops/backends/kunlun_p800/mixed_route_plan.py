"""Launch the mixed expert route plan with one device-to-host extent read."""

import torch
import triton
import triton.language as tl
from triton.experimental import tle


from . import mixed_route_entries


@triton.jit
def _mixed_m_extents(counts, prefix, sizes):
    tle.raw.call(mixed_route_entries.mixed_route_extents, (counts, prefix, sizes))


@triton.jit
def _mixed_m_route_plan(prefix, order, tokens, owners, restore, FULL: tl.constexpr,
          SHORT: tl.constexpr, ROUTES: tl.constexpr, TASK: tl.constexpr):
    tle.raw.call(mixed_route_entries.mixed_route_plan, (
        prefix, order, tokens, owners, restore, tl.program_id(0),
        tl.full((), FULL, tl.int32), tl.full((), SHORT, tl.int32),
        tl.full((), ROUTES, tl.int32), tl.full((), TASK, tl.int32),
    ))


def plan_mixed_routes(counts, order, *, return_prefix=False):
    assert counts.shape == (128,) and counts.dtype == torch.int32 and counts.is_contiguous()
    assert order.ndim == 1 and order.dtype == torch.int64 and order.is_contiguous() and order.numel()
    prefix = torch.empty((3, 128), device=order.device, dtype=torch.int32)
    sizes = torch.empty(2, device=order.device, dtype=torch.int32)
    _mixed_m_extents[(1,)](counts, prefix, sizes)
    full, short = sizes.cpu().tolist()
    tokens = torch.empty(full * 128 + short * 64, device=order.device, dtype=torch.int64)
    owners = torch.empty(full + short, device=order.device, dtype=torch.int32)
    restore = torch.empty(order.numel(), device=order.device, dtype=torch.int32)
    _mixed_m_route_plan[(triton.cdiv(full + short, 32),)](prefix, order, tokens, owners, restore,
                                           full, short, order.numel(), 32)
    plan = (tokens, owners[:full], owners[full:], restore)
    return (*plan, prefix) if return_prefix else plan
