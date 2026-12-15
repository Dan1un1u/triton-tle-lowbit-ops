"""An isolated S5000 native scheduling experiment with signed INT8 QK."""

import ctypes
import math
import os
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl

from quant_attention.attention import _musa_prefill_stage_values


@triton.jit
def _musa_prefill_pack_paged_kv(k, v, ks, vs, table, kl, vl, ksl,
                      ROWS:tl.constexpr, PHYS:tl.constexpr, H:tl.constexpr, D:tl.constexpr,
                      K_STRIDE:tl.constexpr, V_STRIDE:tl.constexpr, KS_STRIDE:tl.constexpr, VS_STRIDE:tl.constexpr,
                      BLOCK:tl.constexpr, PACK_TILE:tl.constexpr, LOG2_SCALE:tl.constexpr,
                      K_HEAD_MAJOR:tl.constexpr = False):
    row = tl.program_id(0) * BLOCK + tl.arange(0,BLOCK)
    col = tl.arange(0,D)
    token = row // H
    head = row % H
    page = tl.load(table + token//64, row<ROWS, -1)
    live = (row<ROWS) & (page>=0) & (page<PHYS)
    within = token%64
    dim = within * H + head
    key_row = head * 64 + within if K_HEAD_MAJOR else dim
    p_k = (page*K_STRIDE + key_row*D)[:,None] + col[None,:]
    p_v = (page*V_STRIDE + head*D*64 + within)[:,None] + col[None,:]*64
    b = tl.load(k+p_k,live[:,None],0)
    a = tl.load(v+p_v,live[:,None],0).to(tl.float32)
    av = tl.load(vs + page*VS_STRIDE + dim,live,0)
    ak = tl.load(ks + page*KS_STRIDE + dim,live,-1.0)
    out = row[:,None]*D+col[None,:]
    tl.store(kl+out,b,row[:,None]<ROWS)
    tl.store(vl+out,a*av[:,None],row[:,None]<ROWS)
    scale_row = (token // PACK_TILE) * PACK_TILE * H + head * PACK_TILE + token % PACK_TILE
    tl.store(ksl+scale_row,ak * LOG2_SCALE,row<ROWS)


_WIDE_CONTEXTS = (8192, 16384, 24576, 32768)
_K64_CONTEXTS = _WIDE_CONTEXTS
_SPLIT_KV_PIPELINE_CONTEXTS = (24576,32768)
use_history_split = True
use_early_prefill = True
use_q160_at_16k = os.environ.get("FLAGOS_S5000_HISTORY_Q160_16K", "0") == "1"
use_shared_boundary = os.environ.get("FLAGOS_S5000_HISTORY_SHARED_BOUNDARY", "0") == "1"
use_shared_boundary_8k = os.environ.get("FLAGOS_S5000_HISTORY_SHARED_BOUNDARY_8K", "0") == "1"
use_qscale_fma = os.environ.get("FLAGOS_S5000_HISTORY_QSCALE_FMA", "0") == "1"
use_cached_anchor = os.environ.get("FLAGOS_S5000_HISTORY_CACHED_ANCHOR", "0") == "1"


@cache
def _entry(wide, uniform_rebase=False, k64=False, split_kv_pipeline=False):
    if split_kv_pipeline:
        filename = "w8a8-prefill-native-k64-pipeline.so"
    elif k64:
        filename = "w8a8-prefill-native-k64.so"
    elif uniform_rebase:
        filename = "w8a8-prefill-native-uniform.so"
    else:
        filename = "w8a8-prefill-native-wide.so" if wide else "w8a8-prefill-native.so"
    library = ctypes.CDLL(str(Path(__file__).with_name(filename)))
    call = library.flagos_paged_w8a8
    call.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 7 + [ctypes.c_float, ctypes.c_void_p]
    call.restype = ctypes.c_int
    return call


@cache
def _history_entries(short_prefix=False, shared_boundary=False, qscale_fma=False, cached_anchor=False,
                     candidate=None):
    if shared_boundary:
        if qscale_fma and cached_anchor:
            prefix = "w8a8-prefill-history-cached-anchor.so"
        else:
            prefix = "w8a8-prefill-history-qscale-fma.so" if qscale_fma else "w8a8-prefill-history-shared-boundary.so"
        names = (prefix, "w8a8-prefill-tail-shared-boundary.so")
    else:
        prefix = "w8a8-prefill-history-16k.so" if short_prefix else "w8a8-prefill-history.so"
        names = (prefix, "w8a8-prefill-causal-tail.so")
    loaded = []
    group_elements = None
    for name in names:
        path = Path(__file__).with_name(name)
        if candidate and name == "w8a8-prefill-history-cached-anchor.so":
            path = Path(candidate)
        library = ctypes.CDLL(str(path))
        call = library.flagos_paged_w8a8_part
        call.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 7 + [ctypes.c_float, ctypes.c_void_p]
        call.restype = ctypes.c_int
        elements = library.flagos_prefill_state_group_elements()
        if elements <= 0 or (group_elements is not None and elements != group_elements):
            raise RuntimeError("S5000 Prefill state layouts differ")
        group_elements = elements
        loaded.append((library, call))
    return loaded, group_elements


history_calls = {}
history_binaries = {}
history_candidate = os.environ.get("FLAGOS_S5000_HISTORY_LIBRARY")


def prefill_paged_attention(q, k, v, block_table, seq_lens, offsets, out, context, scale):
    queries, heads, width = q.codes.shape
    pages, page_size, kv_heads, _ = k.codes.shape
    if (q.codes.device.type != "musa" or q.bits != 8 or not k.page_strided or not v.page_transposed
            or (queries, heads, width, page_size, kv_heads) != (8192, 32, 128, 64, 4)
            or v.codes.shape != k.codes.shape or out.shape != q.codes.shape
            or out.dtype != torch.bfloat16 or not out.is_contiguous()
            or block_table.ndim != 2 or block_table.size(0) != 1 or not block_table.is_contiguous()
            or block_table.dtype != torch.int32 or seq_lens.dtype != torch.int32
            or seq_lens.numel() != 1 or offsets.numel() != 2 or context not in (8192,16384,24576,32768)):
        return False

    wide = context in _WIDE_CONTEXTS and block_table.size(1) >= context // 64
    if k.page_head_major and not wide:
        return False
    lse = torch.empty((heads, queries), dtype=torch.float32, device=q.codes.device)
    k64 = wide and context in _K64_CONTEXTS
    if wide:
        tile = 64 if k64 else 128
        pages = triton.cdiv(context, tile)
        packed_shape = (pages, tile, kv_heads, width)
        key = torch.empty(packed_shape, dtype=torch.int8, device=q.codes.device)
        value = torch.empty(packed_shape, dtype=torch.float16, device=q.codes.device)
        key_scale = torch.empty((pages, kv_heads, tile), dtype=torch.float32, device=q.codes.device)
        rows = pages * tile * kv_heads
        _musa_prefill_pack_paged_kv[(triton.cdiv(rows, 16),)](
            k.codes, v.codes, k.scales, v.scales, block_table, key, value, key_scale,
            rows, k.codes.size(0), kv_heads, width, k.codes.stride(0), v.codes.stride(0),
            k.scales.stride(0), v.scales.stride(0), 16,
            PACK_TILE=tile, LOG2_SCALE=scale * math.log2(math.e),
            K_HEAD_MAJOR=k.page_head_major, num_warps=4,
        )
        table = torch.arange(pages, dtype=torch.int32, device=q.codes.device)[None, :]
    else:
        key, key_scale, table = k.codes, k.scales, block_table
        value = torch.empty(v.codes.shape, dtype=torch.float16, device=q.codes.device)
        page_rows = page_size * kv_heads
        rows = pages * page_rows
        _musa_prefill_stage_values[(triton.cdiv(rows, 16),)](
            v.codes, v.scales, value, rows, page_rows, v.codes.stride(0), v.scales.stride(0), width, 16,
            TRANSPOSED_HEADS=kv_heads, num_warps=4,
        )
    stream = torch.musa.current_stream()
    handle = getattr(stream, "musa_stream", None)
    if handle is None:
        handle = stream.cuda_stream
    uniform_rebase = wide and context in (24576, 32768)
    split_kv_pipeline = k64 and context in _SPLIT_KV_PIPELINE_CONTEXTS
    boundary_inputs = (
        q.codes.data_ptr(), key.data_ptr(), value.data_ptr(), q.scales.data_ptr(),
        key_scale.data_ptr(), table.data_ptr(), seq_lens.data_ptr(), out.data_ptr(), lse.data_ptr(),
    )
    geometry = (
        queries, context, pages, table.size(1), key.stride(0), key_scale.stride(0),
        value.stride(0), scale, handle,
    )
    native_early = k64 and use_early_prefill and context == 8192
    split_16k = k64 and use_early_prefill and context == 16384
    history_split = (split_kv_pipeline or split_16k) and use_history_split
    if native_early and use_shared_boundary and use_shared_boundary_8k:
        history_split = True
    if history_split:
        short_prefix = split_16k and not use_q160_at_16k
        shared_boundary = use_shared_boundary and not short_prefix
        parts, group_elements = _history_entries(
            short_prefix, shared_boundary, use_qscale_fma and shared_boundary, use_cached_anchor, history_candidate,
        )
        state = torch.empty((heads, triton.cdiv(queries, 32), group_elements),
                            device=q.codes.device, dtype=torch.float32)
        for _, launch in parts:
            status = launch(*boundary_inputs, state.data_ptr(), *geometry)
            if status:
                raise RuntimeError(f"S5000 Prefill part returned MUSA status {status}")
        if context not in history_binaries:
            import hashlib
            history_binaries[context] = [hashlib.sha256(Path(lib._name).read_bytes()).hexdigest()
                                         for lib, _ in parts]
        history_calls[context] = history_calls.get(context, 0) + 1
    else:
        status = _entry(wide, uniform_rebase, k64, split_kv_pipeline or native_early)(*boundary_inputs, *geometry)
        if status:
            raise RuntimeError(f"S5000 native Prefill returned MUSA status {status}")
    return True
