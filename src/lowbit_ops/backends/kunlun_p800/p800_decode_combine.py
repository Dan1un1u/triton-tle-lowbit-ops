"""Fuse the eight token-major Decode routes on P800."""

import triton
import triton.language as tl


@triton.jit
def combine_decode_routes(down, weights, output, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    columns = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), tl.float32)
    for route in tl.static_range(8):
        row = tl.load(down + route * WIDTH + columns).to(tl.float32)
        weight = tl.load(weights + route).to(tl.float32)
        total += row * weight
    tl.store(output + columns, total)
