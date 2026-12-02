"""Use logical C8 K/V with the retained Cube/Vector prefill schedule."""

from contextlib import ExitStack
import ctypes
from hashlib import sha256
import inspect
from pathlib import Path
from unittest.mock import patch

import torch
import triton
import triton.language as tl
from triton.backends.ascend.driver import NPUUtils

from c8_graph_kv import quantize
from quant_attention import attention_ascend_carried as carried, cache
from resident_key import ResidentKey
from verify_resident import LinkedPrefix, ResidentPoolSource


QUERY = 8192
CONTEXT = 32768
HEADS = 16
KV_HEADS = 2
DIM = 128
PAGE = 128
C8_PAGE = 512
PAGES = CONTEXT // PAGE
RESIDENT_ABI_PAGES = 768


@triton.jit
def fold_k_scale_into_int8_query(
    query, key_scale, codes, exact_scale, handoff_scale, TS: tl.constexpr, HS: tl.constexpr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr,
    HANDOFF_FACTOR: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token, head = row // Q_HEADS, row % Q_HEADS
    channel = tl.arange(0, DIM)
    source = token[:, None] * TS + head[:, None] * HS + channel[None, :]
    group = head // (Q_HEADS // KV_HEADS)
    factor = tl.load(key_scale + group[:, None] * DIM + channel[None, :]).to(tl.float32)
    folded = tl.load(query + source).to(tl.float32) * factor
    maximum = tl.max(tl.abs(folded), axis=1)
    scale = tl.where(maximum > 0, tl.div_rn(maximum, 127.0), 1.0)
    tl.store(codes + row[:, None] * DIM + channel[None, :], quantize(folded, scale[:, None]))
    tl.store(exact_scale + row, scale)
    if HANDOFF_FACTOR != 1:
        tl.store(handoff_scale + row, scale * HANDOFF_FACTOR)


@triton.jit
def fold_grouped_key_scale(
    query, key_scale, codes, exact_scale, handoff_scale, TS: tl.constexpr, HS: tl.constexpr,
    Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr, TOKENS: tl.constexpr,
    HANDOFF_FACTOR: tl.constexpr, DIVIDE_EXACT: tl.constexpr,
):
    group_width: tl.constexpr = Q_HEADS // KV_HEADS
    pid = tl.program_id(0)
    group = pid % KV_HEADS
    local_rows = tl.arange(0, group_width * TOKENS)
    token = pid // KV_HEADS * TOKENS + local_rows // group_width
    head = group * group_width + local_rows % group_width
    channel = tl.arange(0, DIM)
    source = token[:, None] * TS + head[:, None] * HS + channel[None, :]
    factor = tl.load(key_scale + group * DIM + channel).to(tl.float32)
    folded = tl.load(query + source).to(tl.float32) * factor[None, :]
    maximum = tl.max(tl.abs(folded), axis=1)
    if DIVIDE_EXACT:
        scale = tl.where(maximum > 0, tl.div_rn(maximum, 127.0), 1.0)
    else:
        scale = tl.where(maximum > 0, maximum * (1.0 / 127.0), 1.0)
    rows = token * Q_HEADS + head
    tl.store(codes + rows[:, None] * DIM + channel[None, :], quantize(folded, scale[:, None]))
    tl.store(exact_scale + rows, scale)
    if HANDOFF_FACTOR != 1:
        tl.store(handoff_scale + rows, scale * HANDOFF_FACTOR)


@triton.jit
def expand_shared_value_bf16_nz(
    source, scales, target, PAGE: tl.constexpr, C8_PAGE: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    groups: tl.constexpr = DIM // 16
    tiles_per_page: tl.constexpr = HEADS * groups * (PAGE // ROWS)
    page = pid // tiles_per_page
    local = pid % tiles_per_page
    head = local // (groups * (PAGE // ROWS))
    group = local // (PAGE // ROWS) % groups
    rows = local % (PAGE // ROWS) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, 16)
    item = page * PAGE + rows
    tile = (item // C8_PAGE * HEADS + head) * (DIM // 32) + group // 2
    address = (tile * C8_PAGE + item % C8_PAGE) * 32 + group % 2 * 16
    code = tl.load(source + address[:, None] + lane[None, :]).to(tl.float32)
    scale = tl.load(scales + head * DIM + group * 16 + lane).to(tl.float32)
    output = ((page * HEADS + head) * groups + group) * PAGE * 16
    tl.store(target + output + rows[:, None] * 16 + lane[None, :], (code * scale[None, :]).to(tl.bfloat16))


@triton.jit
def expand_shared_value_bf16_paired(
    source, scales, target, PAGE: tl.constexpr, C8_PAGE: tl.constexpr,
    HEADS: tl.constexpr, DIM: tl.constexpr, ROWS: tl.constexpr,
    FIRST_PAGE: tl.constexpr = 0,
):
    pid = tl.program_id(0)
    groups: tl.constexpr = DIM // 32
    tiles_per_page: tl.constexpr = HEADS * groups * (PAGE // ROWS)
    page = pid // tiles_per_page + FIRST_PAGE
    local = pid % tiles_per_page
    head = local // (groups * (PAGE // ROWS))
    group = local // (PAGE // ROWS) % groups
    rows = local % (PAGE // ROWS) * ROWS + tl.arange(0, ROWS)
    lane = tl.arange(0, 32)
    item = page * PAGE + rows
    tile = (item // C8_PAGE * HEADS + head) * groups + group
    address = (tile * C8_PAGE + item % C8_PAGE) * 32
    code = tl.load(source + address[:, None] + lane[None, :]).to(tl.float32)
    scale = tl.load(scales + head * DIM + group * 32 + lane).to(tl.float32)
    values = (code * scale[None, :]).to(tl.bfloat16).reshape((ROWS, 2, 16))
    half = tl.arange(0, 2)
    col = tl.arange(0, 16)
    output = ((page * HEADS + head) * groups + group) * 2 * PAGE * 16
    address = output + half[None, :, None] * PAGE * 16 + rows[:, None, None] * 16 + col[None, None, :]
    tl.store(target + address, values)


@triton.jit
def prepare_rejected_shared_kv(
    enabled, key, value, value_scale, dense_key, dense_value,
    ACTIVE_PAGES: tl.constexpr, PAGES: tl.constexpr, PAGE: tl.constexpr,
    C8_PAGE: tl.constexpr, HEADS: tl.constexpr, DIM: tl.constexpr,
):
    workers: tl.constexpr = 32
    rejected = tl.load(enabled + tl.arange(0, workers)) != 0
    if tl.max(rejected.to(tl.int32), axis=0) != 0:
        work = tl.program_id(0)
        channels = tl.arange(0, DIM)
        for tile in range(work, ACTIVE_PAGES * HEADS * 2, workers * 2):
            page, head = tile // (HEADS * 2), tile // 2 % HEADS
            rows = tile % 2 * (PAGE // 2) + tl.arange(0, PAGE // 2)
            items = page * PAGE + rows
            start = (items // C8_PAGE * HEADS + head) * (DIM // 32)
            channel_group = channels // 32
            addr = ((start[:, None] + channel_group[None, :]) * C8_PAGE
                    + items[:, None] % C8_PAGE) * 32 + channels[None, :] % 32
            k = tl.load(key + addr)
            k_dst = ((page * HEADS + head) * PAGE + rows[:, None]) * DIM + channels[None, :]
            tl.store(dense_key + k_dst, k)
            v = tl.load(value + addr).to(tl.float32)
            scale = tl.load(value_scale + head * DIM + channels).to(tl.float32)
            v = (v * scale[None, :]).to(tl.bfloat16).to(tl.float16)
            v_dst = ((head * PAGES + page) * PAGE + rows[:, None]) * DIM + channels[None, :]
            tl.store(dense_value + v_dst, v)


def _entry_with_shared_descriptor(module):
    original = module.npu_paired_paged_prefill
    source = inspect.getsource(original)
    lines = (
        '            prefix_table = torch.empty((136,), dtype=torch.int32, device=device)\n'
        '            prepare_kv_with_plan(k, v, table, prepared, 128, prefix_table, value_head_scales)\n'
    )
    if source.count(lines) != 1:
        raise ValueError("The verified prefill descriptor hook changed")
    source = source.replace(lines, "            prefix_table = shared_c8_descriptor\n")
    namespace = {}
    exec(compile(source, inspect.getfile(original), "exec"), module.__dict__, namespace)
    return namespace[original.__name__]


def _load_native_q_fold(path, rows):
    runtime = ctypes.CDLL("libruntime.so")
    pointer = ctypes.c_void_p
    runtime.rtKernelLaunch.argtypes = [pointer, ctypes.c_uint32, pointer, ctypes.c_uint32,
                                      pointer, pointer]
    runtime.rtKernelLaunch.restype = ctypes.c_int
    handle = NPUUtils().load_binary(f"flagos_fold_c8_q_rows{rows}", path.read_bytes(), 0,
                                    torch.npu.current_device(), "aiv")
    assert handle[0] and handle[1]

    def launch(*buffers):
        args = (pointer * len(buffers))(*(tensor.data_ptr() for tensor in buffers))
        rc = runtime.rtKernelLaunch(handle[1], 48, args, ctypes.sizeof(args), None,
                                    torch.npu.current_stream().npu_stream)
        assert rc == 0, rc

    return launch


class SharedNZPrefill:
    """Per-worker scratch and compiled kernels shared by all layers."""

    def __init__(self, module, device, directory, binaries):
        directory.mkdir()
        self.module = module
        self.entry = _entry_with_shared_descriptor(module)
        self.links = {}
        for mode, binary in binaries.items():
            work = directory / mode
            work.mkdir()
            self.links[mode] = LinkedPrefix(ResidentPoolSource(), binary, work)
        self.binary_ids = {name: sha256(path.read_bytes()).hexdigest() for name, path in binaries.items()}

        self.table = torch.arange(PAGES, dtype=torch.int32, device=device).view(1, PAGES)
        self.lengths = {
            context: torch.tensor([context], dtype=torch.int32, device=device)
            for context in (2 * QUERY, 3 * QUERY, CONTEXT)
        }
        self.offsets = self.table.new_tensor([0, QUERY])
        pairs = torch.arange(PAGES // 2, dtype=torch.int32)
        left, right = pairs * 2, pairs * 2 + 1
        descriptors = left | (right << 14) | (3 << 28)
        trailer = torch.tensor([1065353216, 1065353216, 0, 1, 0, 0, 0, 0], dtype=torch.int32)
        self.descriptor = torch.cat((descriptors, trailer)).to(device)
        self.ones = torch.ones((KV_HEADS,), dtype=torch.float32, device=device)
        key_shape = (RESIDENT_ABI_PAGES, KV_HEADS, PAGE)
        self.fallback_key = ResidentKey(
            torch.empty((*key_shape, DIM), dtype=torch.int8, device=device),
            torch.ones(key_shape, dtype=torch.float32, device=device),
            torch.zeros((2,), dtype=torch.int32, device=device),
        )
        self.values_bf16 = torch.empty((PAGES, KV_HEADS, DIM // 16, PAGE, 16), dtype=torch.bfloat16, device=device)
        self.fallback_value = torch.empty((1, KV_HEADS, PAGES // 2, PAGE * 2, DIM),
                                         dtype=torch.float16, device=device)
        self.query = cache.QuantizedRows(
            torch.empty((QUERY, HEADS, DIM), dtype=torch.int8, device=device),
            torch.empty((QUERY, HEADS), dtype=torch.float32, device=device), DIM, 8,
        )
        self.handoff_scale = torch.empty_like(self.query.scales)
        self.fold_launches = self.expand_launches = 0
        self.native_fold = None
        self.reject_flags = None

    def prepare_value(self, packed, value_scale, context=CONTEXT, begin=0):
        assert packed.shape[1:] == (KV_HEADS, DIM // 32, C8_PAGE, 32) and packed.dtype == torch.int8
        assert begin % C8_PAGE == context % C8_PAGE == 0 and 0 <= begin < context <= CONTEXT
        grid = ((context - begin) // PAGE * KV_HEADS * (DIM // 32),)
        expand_shared_value_bf16_paired[grid](
            packed, value_scale, self.values_bf16, PAGE, C8_PAGE, KV_HEADS, DIM, PAGE, begin // PAGE,
            num_warps=4, multibuffer=False,
        )
        self.expand_launches += 1

    def prepare_query(self, query, key_scale, mode, native_q=False):
        assert query.shape == self.query.codes.shape and query.dtype == torch.bfloat16
        assert query.stride(-1) == 1 and key_scale.shape == (KV_HEADS, DIM)
        if native_q:
            assert query.is_contiguous() and key_scale.is_contiguous() and key_scale.dtype == torch.bfloat16
            if self.native_fold is None:
                self.native_fold = _load_native_q_fold(Path("/native-q-fold/native-c8-q-fold.o"), 64)
            self.native_fold(query, key_scale, self.query.codes, self.query.scales, self.handoff_scale)
            self.fold_launches += 1
            return
        tiles = 2
        factor = 1 if mode == "f16" else 8
        fold_grouped_key_scale[(QUERY // tiles * KV_HEADS,)](
            query, key_scale, self.query.codes, self.query.scales, self.handoff_scale,
            *query.stride()[:2], HEADS, KV_HEADS, DIM, tiles, factor, True,
            num_warps=4, multibuffer=False,
        )
        self.fold_launches += 1

    def attend(self, packed, scales, context, output, mode, observe=False, prepared=None):
        link = self.links[mode]
        original_pack = self.module.pack_rejected_bits
        original_guard = self.module.prepare_epilogue_fallback_tiles
        query, fast = (self.query, self.handoff_scale) if prepared is None else prepared
        scale = query.scales if mode == "f16" else fast
        state = self

        def buffers(k, table):
            assert k is state.fallback_key and table is state.table
            return k.packed_codes, k.packed_scales, k.words, state.fallback_value, state.values_bf16

        class SharedLink:
            def __getitem__(self, grid):
                kernel = link[grid]

                def run(q, k, v, qs, words, *args, **kwargs):
                    kernel(q, packed[0], v, scale, words, *args, **kwargs)
                return run

        class FallbackPack:
            def __getitem__(self, grid):
                pack = original_pack[grid]

                def run(enabled, *args, **kwargs):
                    pack(enabled, *args, **kwargs)
                    prepare_rejected_shared_kv[(grid[0] * 2,)](
                        enabled, *packed, scales[1], state.fallback_key.packed_codes, state.fallback_value,
                        context // PAGE, PAGES, PAGE, C8_PAGE, KV_HEADS, DIM, num_warps=4, multibuffer=False,
                    )
                return run

        class Guard:
            def __getitem__(self, grid):
                kernel = original_guard[grid]

                def run(raw_flags, prefix_flags, *args, **kwargs):
                    kernel(raw_flags, prefix_flags, *args, **kwargs)
                    state.reject_flags = prefix_flags
                return run

        with ExitStack() as stack:
            stack.enter_context(patch.object(self.module, "kv_buffers", buffers))
            stack.enter_context(patch.object(self.module, "shared_c8_descriptor", self.descriptor, create=True))
            stack.enter_context(patch.object(self.module, "pack_rejected_bits", FallbackPack()))
            stack.enter_context(patch.object(carried, "token_prefill_carried", SharedLink()))
            if observe:
                stack.enter_context(patch.object(self.module, "prepare_epilogue_fallback_tiles", Guard()))
            return self.entry(
                query, self.fallback_key, None, self.table, self.lengths[context], self.offsets,
                QUERY, CONTEXT, output, value_head_scales=self.ones, workspace_tiles=128,
                carry_pv=True, grouped_fallback=True, fused_kv=True, normalize_tokens=32, packed_page_indices=True,
            )

    def run(self, query, packed, scales, context, output, mode, *, stage_value=False,
            observe=False, native_q=False):
        if stage_value:
            self.prepare_value(packed[1], scales[1])
        self.prepare_query(query, scales[0], mode, native_q=native_q)
        return self.attend(packed, scales, context, output, mode, observe)
