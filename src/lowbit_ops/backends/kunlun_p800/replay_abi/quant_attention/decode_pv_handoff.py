"""P800 Decode PV, independently configurable launch and final reduction."""

import triton
import triton.language as tl
from triton.experimental import tle

from . import decode_pv_merge_payload as payload


@triton.jit
def pv_one_launch(ready, values, weights, partial, CODE_PAGE: tl.constexpr):
    head, part = tl.program_id(0), tl.program_id(1)
    rows = head * 8 + tl.arange(0, 8)
    slots = tl.arange(0, 128)
    columns = tl.arange(0, 128)
    result = tl.zeros((8, 128), tl.float32)
    pages = tl.minimum(8, 260 - part * 8)
    for offset in range(pages):
        page = part * 8 + offset
        coeff = tl.load(ready + (rows[:, None] * 260 + page) * 128 + slots[None, :])
        cache_rows = slots * 4 + head
        value = tl.load(values + page * CODE_PAGE + cache_rows[:, None] * 128 + columns[None, :])
        tile = tl.dot(coeff, value.to(tl.float16), out_dtype=tl.float32)
        weight = tl.load(weights + rows * 260 + page)
        result += tile * weight[:, None]
    target = (rows[:, None] * 33 + part) * 128 + columns[None, :]
    tl.store(partial + target, result)


@triton.jit
def merge_local(partial, output):
    tle.raw.call(payload.reduce_decode_parts_raw, (
        partial, output, tl.program_id(0), tl.full((), 4, tl.int32),
    ))
