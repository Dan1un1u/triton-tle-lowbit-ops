"""A KV-head-major mirror of the existing FP32 scales within reserved cache pages."""
import os

import torch
import triton
import triton.language as tl

use_head_major_scales = os.environ.get("FLAGOS_S5000_DECODE_SCALE_ORDER", "0") == "1"


def make_scale_views(key_storage, value_storage):
    # Each FP16/BF16 physical page reserves enough bytes for the INT8 codes,
    # standard FP32 scales and a second FP32 view for the Decode reader.
    pages, slots, heads, width = key_storage.shape
    if (slots, heads, width) != (64, 4, 128) or value_storage.shape != key_storage.shape:
        return None
    rows = slots * heads
    offset = rows * width // 4 + rows

    def view(storage):
        raw_words = storage.view(torch.float32).view(pages, -1)
        if offset + rows > raw_words.size(1):
            raise ValueError("the S5000 KV scale mirror does not fit in the reserved page")
        return raw_words[:, offset:offset + rows].view(pages, heads, slots)

    return view(key_storage), view(value_storage)


@triton.jit
def _copy_scales(k, v, kh, vh, slots, N: tl.constexpr, PAGES: tl.constexpr,
                 KSTRIDE: tl.constexpr, VSTRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + row // 4, row < N * 4, -1)
    valid = (row < N * 4) & (slot >= 0) & (slot < PAGES * 64)
    page = slot // 64
    local = slot % 64
    head = row % 4
    source = local * 4 + head
    target = head * 64 + local
    tl.store(kh + page * KSTRIDE + target, tl.load(k + page * KSTRIDE + source, valid, 0.0), valid)
    tl.store(vh + page * VSTRIDE + target, tl.load(v + page * VSTRIDE + source, valid, 0.0), valid)


def mirror_scales(k, v, head_scales, slots):
    if slots.numel():
        _copy_scales[(triton.cdiv(slots.numel() * 4, 128),)](
            k, v, *head_scales, slots, slots.numel(), k.size(0), k.stride(0), v.stride(0), 128,
            num_warps=4,
        )
