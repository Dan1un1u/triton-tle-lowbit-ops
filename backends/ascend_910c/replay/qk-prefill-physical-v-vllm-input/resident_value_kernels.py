"""Physical V cache packing and page descriptors for the 910C prefill."""

import triton
import triton.language as tl


@triton.jit
def pack_physical_value(value, packed, slots, VP: tl.constexpr, VR: tl.constexpr,
                        VH: tl.constexpr, USE_SLOTS: tl.constexpr):
    ordinal = tl.program_id(0)
    head = tl.program_id(1)
    physical = ordinal
    if USE_SLOTS:
        physical = (tl.load(slots + ordinal * 128) // 128).to(tl.int32)
    rows = tl.arange(0, 128)
    columns = tl.arange(0, 128)
    row = physical * VP + rows * VR + head * VH
    values = tl.load(value + row[:, None] + columns[None, :])
    nz = tl.permute(tl.reshape(values.to(tl.bfloat16), (128, 8, 16)), (1, 0, 2))
    groups = tl.arange(0, 8)
    within = tl.arange(0, 16)
    target = ((physical * 2 + head) * 8 + groups[:, None, None]) * (128 * 16)
    target = target + rows[None, :, None] * 16 + within[None, None, :]
    tl.store(packed + target, nz)


@triton.jit
def prepare_descriptors(table, descriptors, head_scales, PHYSICAL: tl.constexpr):
    pair = tl.arange(0, 128)
    left = tl.load(table + 2 * pair)
    right = tl.load(table + 2 * pair + 1)
    left_valid = (left >= 0) & (left < PHYSICAL)
    right_valid = (right >= 0) & (right < PHYSICAL)
    left_page = tl.where(left_valid, left, 0)
    right_page = tl.where(right_valid, right, 0)
    tl.store(descriptors + pair, left_page | (right_page << 14)
             | (left_valid.to(tl.int32) << 28) | (right_valid.to(tl.int32) << 29))
    first = tl.min(tl.where(left_valid, 2 * pair, tl.where(right_valid, 2 * pair + 1, 256)), axis=0)
    tl.store(descriptors + 130, first)
    tl.store(descriptors + 131, tl.min((left_valid & right_valid).to(tl.int32), axis=0))
    head = tl.arange(0, 2)
    tl.store(descriptors + 128 + head, tl.load(head_scales + head).to(tl.int32, bitcast=True))


@triton.jit
def pack_and_describe(codes, physical_value, slots, table, descriptors, head_scales,
                      VP: tl.constexpr, VR: tl.constexpr, VH: tl.constexpr, PHYSICAL: tl.constexpr):
    pack_physical_value(codes, physical_value, slots, VP, VR, VH, True)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        prepare_descriptors(table, descriptors, head_scales, PHYSICAL)
