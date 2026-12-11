"""Reduce expert Down outputs using the original token and route order."""

import torch
import triton
import triton.language as tl

from .triton_load import is_kunlun_backend


@triton.jit
def _combine_routes(
    down, weights, inverse, out, WIDTH: tl.constexpr, TOP_K: tl.constexpr,
    BLOCK: tl.constexpr, SORTED: tl.constexpr,
):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    route = token * TOP_K + tl.arange(0, TOP_K)
    row = tl.load(inverse + route) if SORTED else route
    value = tl.load(down + row[:, None] * WIDTH + col[None, :]).to(tl.float32)
    scale = tl.load(weights + route).to(tl.float32)
    result = tl.sum(value * scale[:, None], axis=0)
    tl.store(out + token * WIDTH + col, result)


def combine_routes(down, weights, inverse=None, *, block_width=256, num_warps=4):
    """Gather each token's expert rows, sum in FP32, and write the Down dtype.

    An inverse map gives the physical Down row for each token-major route.
    """
    if down.ndim != 2 or weights.ndim != 2 or down.device != weights.device:
        raise ValueError("down and weights must be matrices on the same device")
    tokens, top_k = weights.shape
    width = down.shape[1]
    routes = tokens * top_k
    if inverse is None:
        if down.shape[0] != routes:
            raise ValueError("down must have one row per route when no inverse map is supplied")
    elif (inverse.shape != (routes,) or inverse.device != down.device
            or inverse.dtype not in (torch.int32, torch.int64)):
        raise ValueError("inverse must be an integer index for each route on the Down device")
    if down.device.type == "cuda" and is_kunlun_backend():
        from backends.kunlun_p800.raw_prefill import try_combine_expert_routes

        result = try_combine_expert_routes(down, weights, inverse)
        if result is not None:
            return result
    elif (down.device.type != "cpu" and top_k > 0 and top_k == triton.next_power_of_2(top_k)
            and width % block_width == 0 and down.is_contiguous() and weights.is_contiguous()
            and (inverse is None or inverse.is_contiguous())):
        output = torch.empty((tokens, width), device=down.device, dtype=down.dtype)
        if tokens and width:
            _combine_routes[(tokens, width // block_width)](
                down, weights, inverse, output, width, top_k, block_width, inverse is not None,
                num_warps=num_warps,
            )
        return output

    selected = down if inverse is None else down.index_select(0, inverse)
    return (selected.reshape(tokens, top_k, width).float() * weights.float()[..., None]).sum(1).to(down.dtype)
