"""Candidate cache layout and graph-safe preparation for the fixed paged prefill."""
from contextlib import ExitStack
from functools import partial
import inspect
from unittest.mock import patch

import torch
import triton
import triton.language as tl

import resident_key
from fallback_inputs import pack_fallback_inputs
from split_write import write as split_write
from resident_v_writer import write as direct_write
from replay_fallback import PAGE, Q, entry_with_width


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
def gather_fp16_when_rejected(codes, table, output, enabled, VP: tl.constexpr,
                              VR: tl.constexpr, VH: tl.constexpr, PHYSICAL: tl.constexpr):
    worker = tl.arange(0, 32)
    # Signed bitmap words can be negative when worker lane 31 needs a fallback.
    active = tl.load(enabled + worker) != 0
    if tl.max(active.to(tl.int32), axis=0) != 0:
        page = tl.program_id(0)
        head = tl.program_id(1)
        physical = tl.load(table + page)
        physical = tl.where((physical >= 0) & (physical < PHYSICAL), physical, 0)
        rows = tl.arange(0, 128)
        columns = tl.arange(0, 128)
        row = physical * VP + rows * VR + head * VH
        values = tl.load(codes + row[:, None] + columns[None, :])
        target = ((head * 256 + page) * 128 + rows[:, None]) * 128 + columns[None, :]
        tl.store(output + target, values.to(tl.float16))



@triton.jit
def gather_fp16_compact(codes, table, output, enabled, VP: tl.constexpr, VR: tl.constexpr,
                        VH: tl.constexpr, PHYSICAL: tl.constexpr, WORKERS: tl.constexpr):
    worker = tl.arange(0, 32)
    active = tl.load(enabled + worker) != 0
    if tl.max(active.to(tl.int32), axis=0) != 0:
        rows = tl.arange(0, 128)
        columns = tl.arange(0, 128)
        worker_id = tl.program_id(0)
        for tile in range(worker_id, 512, WORKERS):
            page = tile % 256
            head = tile // 256
            physical = tl.load(table + page)
            physical = tl.where((physical >= 0) & (physical < PHYSICAL), physical, 0)
            row = physical * VP + rows * VR + head * VH
            values = tl.load(codes + row[:, None] + columns[None, :])
            target = (tile * 128 + rows[:, None]) * 128 + columns[None, :]
            tl.store(output + target, values.to(tl.float16))



@triton.jit
def pack_and_describe(codes, physical_value, slots, table, descriptors, head_scales,
                      VP: tl.constexpr, VR: tl.constexpr, VH: tl.constexpr, PHYSICAL: tl.constexpr):
    pack_physical_value(codes, physical_value, slots, VP, VR, VH, True)
    if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
        prepare_descriptors(table, descriptors, head_scales, PHYSICAL)


class ResidentValue:
    """The true V cache for the mixed kernel is written by physical page, once per update."""

    def __init__(self, replay, initial_slots):
        self.replay = replay
        self.mode = "joined"
        self.update_slots = None
        self.pages = replay.shadow_v.codes.shape[0]
        assert 256 < self.pages <= 16384
        self.physical = torch.empty((self.pages, 2, 8, 128, 16), dtype=torch.bfloat16, device=replay.q.device)
        self.fallback_temporary = torch.empty((1, 2, 128, 256, 128), dtype=torch.float16, device=replay.q.device)
        slots = initial_slots.cpu().long().view(-1, PAGE)
        offsets = torch.arange(PAGE)
        assert torch.equal(slots, slots[:, :1] + offsets)
        physical = slots[:, 0] // PAGE
        assert torch.equal(slots[:, 0] % PAGE, torch.zeros_like(physical))
        assert physical.unique().numel() == Q // PAGE
        assert int(physical.min()) >= 0 and int(physical.max()) < self.pages
        self.written_pages = physical
        source = inspect.getsource(replay.module.npu_paired_paged_prefill)
        before = "        if grouped_fallback:\n            prepare_epilogue_fallback_tiles["
        after = "            pack_rejected_bits["
        assert source.count(before) == source.count(after) == 1
        source = source.replace(after, "            prepare_value_if_rejected(v, table, value, enabled)\n" + after)
        namespace = {}
        exec(compile(source, inspect.getfile(replay.module), "exec"), replay.module.__dict__, namespace)
        self.entry = partial(entry_with_width, namespace["npu_paired_paged_prefill"], 128, True)
        joined = source.replace("            prepare_value_if_rejected(v, table, value, enabled)\n", "")
        before = "pack_rejected_bits[(workers, 2, 1)]("
        assert joined.count(before) == 1
        joined = joined.replace(before, "pack_joined_fallback(v, table, value,")
        compiled = {}
        exec(compile(joined, inspect.getfile(replay.module), "exec"), replay.module.__dict__, compiled)
        self.joined = partial(entry_with_width, compiled["npu_paired_paged_prefill"], 128, True)

    def pack(self, value, slots=None):
        use_slots = slots is not None
        slot_pointer = slots if use_slots else self.replay.device_table
        pages = (Q // PAGE) if use_slots else self.pages
        pack_physical_value[(pages, 2)](
            value.codes, self.physical, slot_pointer, *value.codes.stride()[:3], use_slots,
            num_warps=4, multibuffer=False,
        )

    def verify(self):
        canonical = self.replay.shadow_v.codes.cpu().permute(0, 2, 1, 3)
        expected = canonical.reshape(self.pages, 2, 128, 8, 16).permute(0, 1, 3, 2, 4).bfloat16()
        assert torch.equal(self.physical.cpu(), expected)

    def append(self, quantize, q, k, v, slots, key, value, **kwargs):
        if self.mode in ("split_writer", "packed_pv", "direct"):
            value_head_scales = kwargs["value_head_scales"]
            _, page_size, heads = resident_key.cache._validate_cache_write(k, v, slots, key, value)
            resident_key.cache._validate_source(q)
            resident_key.cache._validate_value_head_scales(value_head_scales, heads, q.device)
            assert page_size == 128 and isinstance(key, resident_key.ResidentKey) and value.bits == 8
            result = quantize(q)
            if self.mode == "direct":
                direct_write(k, v, slots, key, value, value_head_scales, self.physical)
                return result
            split_write(k, v, slots, key, value, value_head_scales, key_tokens=64)
        else:
            result = self.baseline_append(quantize, q, k, v, slots, key, value, **kwargs)
        if self.mode in ("split_writer", "packed_pv"):
            self.update_slots = slots
        else:
            self.pack(value, slots)
        return result

    def buffers(self, key, table):
        assert table.shape == (1, 256)
        return (key.packed_codes, key.packed_scales, key.words, self.fallback_temporary, self.physical)

    def prepare(self, key, value, table, prepared, tile, descriptors, head_scales):
        assert tile == 128 and prepared[4] is self.physical
        if self.update_slots is None:
            prepare_descriptors[(1,)](table, descriptors, head_scales, self.pages, num_warps=4, multibuffer=False)
        else:
            pack_and_describe[(Q // PAGE, 2)](
                value.codes, self.physical, self.update_slots, table, descriptors, head_scales,
                *value.codes.stride()[:3], self.pages, num_warps=4, multibuffer=False,
            )

    def fallback(self, value, table, output, enabled):
        assert enabled.shape == (32,)
        if self.mode != "split":
            workers = 32
            gather_fp16_compact[(workers,)](
                value.codes, table, output, enabled, *value.codes.stride()[:3], self.pages, workers,
                num_warps=4, multibuffer=False,
            )
            return
        gather_fp16_when_rejected[(256, 2)](
            value.codes, table, output, enabled, *value.codes.stride()[:3], self.pages,
            num_warps=4, multibuffer=False,
        )

    def pack_joined_fallback(self, value, table, temporary, enabled, query_codes, query_scales, offsets,
                             query, scales, span, tiles, max_query, tokens, heads, **kwargs):
        assert enabled.shape == (32,)
        pack_fallback_inputs[(32, 2, 1)](
            enabled, query_codes, query_scales, offsets, query, scales, value.codes, table, temporary,
            span, tiles, max_query, tokens, heads, *value.codes.stride()[:3], self.pages, **kwargs,
        )

    def run(self, boundary, output, mode):
        self.mode = mode
        self.update_slots = None
        self.baseline_append = resident_key.append
        replay = self.replay
        with ExitStack() as stack:
            stack.enter_context(patch.object(replay.module, "kv_buffers", self.buffers))
            stack.enter_context(patch.object(replay.module, "prepare_kv_with_plan", self.prepare))
            stack.enter_context(patch.object(replay.module, "prepare_value_if_rejected", self.fallback, create=True))
            stack.enter_context(patch.object(replay.module, "pack_joined_fallback", self.pack_joined_fallback, create=True))
            stack.enter_context(patch.object(replay, "entries", {32: self.joined}))
            stack.enter_context(patch.object(resident_key, "append", self.append))
            return replay.run(32, boundary, output)
