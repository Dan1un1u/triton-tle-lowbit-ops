"""Pack value pages in logical pairs for the single-request prefill experiment."""

import torch
import triton
import triton.language as tl

from replay_fallback import N, PAGE, Q
from resident_value import ResidentValue, prepare_descriptors


@triton.jit
def pack_logical_value(codes, paired, table, FIRST: tl.constexpr, VP: tl.constexpr,
                       VR: tl.constexpr, VH: tl.constexpr, PHYSICAL: tl.constexpr):
    page = FIRST + tl.program_id(0)
    head = tl.program_id(1)
    physical = tl.load(table + page)
    physical = tl.where((physical >= 0) & (physical < PHYSICAL), physical, 0)
    rows = tl.arange(0, 128)
    columns = tl.arange(0, 128)
    row = physical * VP + rows * VR + head * VH
    values = tl.load(codes + row[:, None] + columns[None, :])
    nz = tl.permute(tl.reshape(values.to(tl.bfloat16), (128, 8, 16)), (1, 0, 2))
    groups = tl.arange(0, 8)
    within = tl.arange(0, 16)
    target = ((head * 128 + page // 2) * 8 + groups[:, None, None]) * (256 * 16)
    target += ((page % 2) * 128 + rows[None, :, None]) * 16 + within[None, None, :]
    tl.store(paired + target, nz)


@triton.jit
def update_paired_value(codes, paired, table, descriptors, head_scales, FIRST: tl.constexpr,
                        VP: tl.constexpr, VR: tl.constexpr, VH: tl.constexpr, PHYSICAL: tl.constexpr):
    pack_logical_value(codes, paired, table, FIRST, VP, VR, VH, PHYSICAL)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        prepare_descriptors(table, descriptors, head_scales, PHYSICAL)


class PairedResidentValue(ResidentValue):
    """Keep the prefix by logical page. Repack it before replacing or reordering its table."""

    def __init__(self, replay, slots):
        super().__init__(replay, slots)
        self.physical = torch.empty((2, 128, 8, 256, 16), dtype=torch.bfloat16, device=replay.q.device)
        self.first_page = replay.offset // PAGE
        assert replay.offset % PAGE == 0 and self.first_page + Q // PAGE <= N // PAGE

    def pack(self, value, slots=None):
        assert slots is None, "The new-token update is fused into prepare()."
        pack_logical_value[(N // PAGE, 2)](
            value.codes, self.physical, self.replay.device_table, 0,
            *value.codes.stride()[:3], self.pages, num_warps=4, multibuffer=False,
        )

    def prepare(self, key, value, table, prepared, tile, descriptors, head_scales):
        assert tile == PAGE and prepared[4] is self.physical
        if self.update_slots is None:
            super().prepare(key, value, table, prepared, tile, descriptors, head_scales)
            return
        update_paired_value[(Q // PAGE, 2)](
            value.codes, self.physical, table, descriptors, head_scales, self.first_page,
            *value.codes.stride()[:3], self.pages, num_warps=4, multibuffer=False,
        )

    def verify(self):
        order = self.replay.device_table.cpu().view(-1).long()
        order = torch.where((order >= 0) & (order < self.pages), order, 0)
        logical = self.replay.shadow_v.codes.cpu().index_select(0, order)
        expected = logical.reshape(128, 256, 2, 8, 16).permute(2, 0, 3, 1, 4).bfloat16()
        assert torch.equal(self.physical.cpu(), expected), "Logical page order or value codes changed"
