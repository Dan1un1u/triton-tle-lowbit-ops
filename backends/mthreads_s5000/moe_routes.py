"""Gather and combine the eight routed experts on an S5000 worker."""
import torch
import triton
import triton.language as tl


@triton.jit
def _s5000_prepare_moe_routes(
    codes, scales, sorted_routes, gathered_codes, gathered_scales, inverse,
    ROUTES: tl.constexpr, WIDTH: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr,
):
    sorted_row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = tl.arange(0, WIDTH)
    valid = sorted_row < ROUTES
    route = tl.load(sorted_routes + sorted_row, valid, 0).to(tl.int32)
    token = route // TOP_K
    features = tl.load(codes + token[:, None] * WIDTH + col[None, :], valid[:, None], 0)
    scale = tl.load(scales + token, valid, 0)
    tl.store(gathered_codes + sorted_row[:, None] * WIDTH + col[None, :], features, valid[:, None])
    tl.store(gathered_scales + sorted_row, scale, valid)
    tl.store(inverse + route, sorted_row, valid)


@triton.jit
def _s5000_combine_moe_routes(
    down, weights, inverse, out, WIDTH: tl.constexpr, TOP_K: tl.constexpr,
    BLOCK: tl.constexpr, SORTED: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    route = token * TOP_K + tl.arange(0, TOP_K)
    if SORTED:
        row = tl.load(inverse + route)
    else:
        row = route
    value = tl.load(down + row[:, None] * WIDTH + col[None, :]).to(tl.float32)
    scale = tl.load(weights + route)
    result = tl.sum(value * scale[:, None], axis=0)
    tl.store(out + token * WIDTH + col, result)


def prepare_routes(codes, scales, order, top_k):
    routes, width = order.numel(), codes.shape[1]
    features = torch.empty((routes, width), device=codes.device, dtype=codes.dtype)
    route_scales = torch.empty((routes,), device=scales.device, dtype=scales.dtype)
    inverse = torch.empty((routes,), device=order.device, dtype=torch.int32)
    _s5000_prepare_moe_routes[(triton.cdiv(routes, 16),)](
        codes, scales, order, features, route_scales, inverse, routes, width, top_k, 16, num_warps=8,
    )
    return features, route_scales, inverse


def combine_routes(down, weights, inverse=None):
    tokens, top_k = weights.shape
    width = down.shape[1]
    output = torch.empty((tokens, width), device=down.device, dtype=down.dtype)
    prefill = (tokens, top_k, width) == (8192, 8, 2048) and inverse is not None
    block, warps = (2048, 8) if prefill else (256, 4)
    _s5000_combine_moe_routes[(tokens, width // block)](
        down, weights, inverse, output, width, top_k, block, inverse is not None, num_warps=warps,
    )
    return output
