"""Fused INT8 QK and PV attention over INT8 or packed INT4 activations."""

import math
import os

import torch
import triton

from lowbit_ops.families import family_kernels
from lowbit_ops.quantization.kernel_utils import program_ranges
from lowbit_ops.quantization.tensors import QuantizedRows, attention_shape, paged_cache_shape


def low_bit_attention(
    q: QuantizedRows, k: QuantizedRows, v: QuantizedRows, *,
    causal: bool = False, query_start: int | None = None, softmax_scale: float | None = None,
    log2: bool = False, pv_int8: bool = True, block_queries: int = 32, block_keys: int = 64,
    keys_per_split: int | None = None, grouped_decode: bool = True, output_dtype: torch.dtype = torch.float16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute fused causal or dense GQA with row scales and optional split KV."""
    shape = attention_shape(q, k, v, causal, query_start)
    return _launch_attention(q, k, v, shape, causal=causal, softmax_scale=softmax_scale, log2=log2,
                             pv_int8=pv_int8, block_queries=block_queries, block_keys=block_keys,
                             keys_per_split=keys_per_split, grouped_decode=grouped_decode,
                             output_dtype=output_dtype, out=out)


def low_bit_paged_attention(
    q: QuantizedRows, k: QuantizedRows, v: QuantizedRows, block_table: torch.Tensor,
    seq_lens: torch.Tensor, query_start_loc: torch.Tensor, *, max_query_len: int,
    max_seq_len: int | None = None, causal: bool = True, softmax_scale: float | None = None,
    log2: bool = False, pv_int8: bool = True, block_queries: int = 32, block_keys: int = 64,
    keys_per_split: int | None = None, grouped_decode: bool = True,
    output_dtype: torch.dtype = torch.float16, out: torch.Tensor | None = None,
    reuse_value_sums: bool = False, stage_active_kv: bool = False,
    value_head_scales: torch.Tensor | None = None, running_max: bool = False, paired_pv: bool = False,
    carry_pv: bool = False, num_stages: int | None = None,
    fold_value_scale: bool = False, num_warps: int = 4, transpose_value_pages: bool = False,
    query_head_group: int = 1,
    use_tuned_tile: bool = True, musa_tme: bool = False, prefill_layout: str = 'default',
    prefill_value_tiled: bool = False, prefill_split_causal: bool = False, prefill_pipeline: bool = False,
    prefill_accumulator: str = 'fused', prefill_block_io: bool = False, prefill_resources: dict | None = None,
    prefill_full_prefix: bool = False, prefill_row_major_value: bool = False, prefill_affine_query: bool = False,
) -> torch.Tensor:
    """Read paged KV for trailing queries, optionally using fixed value head scales.

    The fixed scales must be the positive, finite scales used to encode all V pages.
    The Ascend prefill path uses a zero-point-zero, fixed probability scale for INT8 PV.
    Paired PV applies the running FP16 probability anchor once per two adjacent pages.
    Carry PV uses a fixed BF16 prefix anchor when the device confirms the score range.
    Folding applies a fixed V head scale after the FP16 PV accumulation.
    Transposing INT8 V pages places the reduction dimension of FP16 PV contiguously.
    Prefill tiles can group multiple query heads that share the same KV head.
    A matching FLAGOS_TLE_PAGED_TUNING profile supplies prefill launch parameters.
    Compatible MUSA prefill and decode tiles can read pages through TME.
    """
    if num_stages is not None and num_stages < 1:
        raise ValueError("num_stages must be positive")
    if running_max and (value_head_scales is None or pv_int8 or log2):
        raise ValueError("running-max paged prefill requires fixed V scales and floating Softmax with FP16 PV")
    if paired_pv and not running_max:
        raise ValueError("paired prefill PV requires running_max")
    if carry_pv and not paired_pv:
        raise ValueError("carry_pv requires paired prefill PV")
    if ((transpose_value_pages or v.page_transposed)
            and (q.bits != 8 or pv_int8 or stage_active_kv or value_head_scales is not None)):
        raise ValueError("transposed V pages require paged INT8 V with per-token scales and FP16 PV")
    _, page_size, kv_heads = paged_cache_shape(k, v)
    if fold_value_scale:
        if value_head_scales is None or pv_int8 or running_max:
            raise ValueError("folded V scales require the shared floating PV path and fixed head scales")
        from lowbit_ops.ops.attention.cache import _validate_value_head_scales

        _validate_value_head_scales(value_head_scales, kv_heads, v.codes.device)
    if q.codes.ndim != 3 or q.width != k.width or q.codes.shape[1] < 1 or q.codes.shape[1] % kv_heads:
        raise ValueError("use [query tokens, query heads, head width] with whole KV head groups")
    if q.bits != k.bits or q.codes.device != k.codes.device:
        raise ValueError("Q and paged KV must use the same bit width and device")
    if (block_table.ndim != 2 or min(block_table.shape) < 1 or block_table.stride(-1) != 1):
        raise ValueError("block_table needs [batch, blocks] with contiguous rows")
    batch = block_table.shape[0]
    if (seq_lens.shape != (batch,) or query_start_loc.shape != (batch + 1,)
            or not seq_lens.is_contiguous() or not query_start_loc.is_contiguous()):
        raise ValueError("expected contiguous sequence lengths and cumulative query offsets")
    for metadata in (block_table, seq_lens, query_start_loc):
        if metadata.device != q.codes.device or metadata.dtype not in (torch.int32, torch.int64):
            raise ValueError("paged metadata must be integer tensors on the operator device")
    capacity = block_table.shape[1] * page_size
    keys = capacity if max_seq_len is None else max_seq_len
    if not 0 < max_query_len <= keys <= capacity:
        raise ValueError("query and sequence bounds must fit the page table capacity")
    shape = (batch, q.codes.shape[1], kv_heads, max_query_len, keys, 0)
    tuning_path = os.environ.get("FLAGOS_TLE_PAGED_TUNING") if use_tuned_tile else None
    if tuning_path and causal and max_query_len > 1 and not log2 and value_head_scales is None:
        from lowbit_ops.ops.attention.paged_tuning import prefill_schedule, prefill_workload, tuned_tile

        workload = prefill_workload(
            shape, query_tokens=q.codes.shape[0], widths=(q.width, v.width), page_size=page_size,
            bits=q.bits, pv_int8=pv_int8, output_dtype=output_dtype,
            reuse_value_sums=reuse_value_sums, stage_active_kv=stage_active_kv,
            schedule=prefill_schedule(
                prefill_layout=prefill_layout, prefill_accumulator=prefill_accumulator,
                prefill_value_tiled=prefill_value_tiled, prefill_split_causal=prefill_split_causal,
                prefill_pipeline=prefill_pipeline, prefill_block_io=prefill_block_io,
                prefill_full_prefix=prefill_full_prefix, prefill_row_major_value=prefill_row_major_value,
                prefill_affine_query=prefill_affine_query,
            ),
        )
        selected = tuned_tile(tuning_path, q.codes.device, workload)
        if selected is not None:
            (block_queries, block_keys, keys_per_split, num_stages, num_warps,
             transpose_value_pages, query_head_group) = selected
    if (query_head_group < 1 or (q.codes.shape[1] // kv_heads) % query_head_group
            or block_queries % query_head_group or (query_head_group > 1 and max_query_len == 1)):
        raise ValueError("the query head group must divide the tile and each KV head's group of prefill queries")
    if stage_active_kv and q.codes.shape[0]:
        from lowbit_ops.ops.attention.cache import materialize_active_kv

        q, k, v, block_table = materialize_active_kv(q, k, v, block_table, seq_lens, keys)
    return _launch_attention(q, k, v, shape, causal=causal, softmax_scale=softmax_scale, log2=log2,
                             pv_int8=pv_int8, block_queries=block_queries, block_keys=block_keys,
                             keys_per_split=keys_per_split, grouped_decode=grouped_decode,
                             output_dtype=output_dtype, out=out, paged=(block_table, seq_lens, query_start_loc),
                             reuse_value_sums=reuse_value_sums, ordered_pages=stage_active_kv,
                             value_head_scales=value_head_scales, running_max=running_max,
                             paired_pv=paired_pv, carry_pv=carry_pv,
                             num_stages=num_stages, fold_value_scale=fold_value_scale,
                             num_warps=num_warps, transpose_value_pages=transpose_value_pages,
                              query_head_group=query_head_group, musa_tme=musa_tme, prefill_layout=prefill_layout,
                              prefill_value_tiled=prefill_value_tiled, prefill_split_causal=prefill_split_causal,
                              prefill_pipeline=prefill_pipeline, prefill_accumulator=prefill_accumulator,
                              prefill_block_io=prefill_block_io, prefill_resources=prefill_resources,
                              prefill_full_prefix=prefill_full_prefix,
                              prefill_row_major_value=prefill_row_major_value,
                              prefill_affine_query=prefill_affine_query)


def _pad_dense_packed_rows(rows: QuantizedRows) -> QuantizedRows:
    if rows.width % 32 == 0:
        return rows
    width = max(32, triton.next_power_of_2(rows.width))
    codes = rows.codes
    if rows.width % 2:
        codes = torch.cat((codes[..., :-1], codes[..., -1:] & 15), dim=-1)
    codes = torch.nn.functional.pad(codes, (0, width // 2 - codes.shape[-1]))
    return QuantizedRows(codes, rows.scales, width, rows.bits)


def _launch_attention(q, k, v, shape, *, causal, softmax_scale, log2, pv_int8, block_queries,
                      block_keys, keys_per_split, grouped_decode, output_dtype, out, paged=None,
                      reuse_value_sums=False, ordered_pages=False, value_head_scales=None, running_max=False,
                      paired_pv=False, carry_pv=False, num_stages=None,
                       fold_value_scale=False, num_warps=4, transpose_value_pages=False, query_head_group=1,
                       musa_tme=False, prefill_layout='default', prefill_value_tiled=False,
                       prefill_split_causal=False, prefill_pipeline=False, prefill_accumulator='fused',
                       prefill_block_io=False, prefill_resources=None, prefill_full_prefix=False,
                       prefill_row_major_value=False, prefill_affine_query=False):
    batch, heads, kv_heads, queries, keys, start = shape
    device = q.codes.device
    if device.type == "cpu":
        raise ValueError("use accelerator tensors for the Triton-TLE kernel")
    if max(q.width, v.width) > 256:
        raise ValueError("head width must be at most 256")
    staged_kv = prefill_layout != 'default'
    if prefill_accumulator not in ('fused', 'outer', 'fixed-probe', 'guarded'):
        raise ValueError('unsupported Prefill accumulator schedule')
    if not staged_kv and (prefill_value_tiled or prefill_split_causal or prefill_pipeline
                          or prefill_accumulator != 'fused' or prefill_block_io
                          or prefill_row_major_value or prefill_affine_query):
        raise ValueError("Prefill staging options require a staged layout")
    if prefill_split_causal and not causal:
        raise ValueError("separating the causal tail requires causal Attention")
    if prefill_full_prefix and (prefill_accumulator != 'guarded' or not prefill_split_causal
                                or q.codes.shape[0] != batch * queries or (queries * query_head_group) % block_queries):
        raise ValueError("full-prefix layout needs guarded, aligned Prefill blocks with a separate causal tail")
    if prefill_row_major_value and (prefill_value_tiled or prefill_layout == 'staged-tme'):
        raise ValueError("row-major V requires the non-descriptor staged layout")
    if prefill_pipeline and device.type != "npu":
        raise ValueError("the dynamic Cube/Vector pipeline is an NPU compiler option")
    if prefill_layout not in ('default', 'staged', 'staged-reverse', 'staged-tme'):
        raise ValueError("unknown Prefill layout")
    if staged_kv and (
        paged is None or queries <= 1 or pv_int8 or q.bits != 8 or q.width != 128 or v.width != 128
        or q.codes.shape[-1] != 128 or v.codes.shape[-1] != 128 or k.codes.size(1) not in (64, 128)
        or log2 or transpose_value_pages or ordered_pages or fold_value_scale or value_head_scales is not None
        or (prefill_layout == 'staged-tme' and device.type != "musa")
    ):
        raise ValueError("staged Prefill needs paged W8A8 inputs, 128-wide heads and floating PV")
    query_choices = (16, 32, 64, 128, 256, 512) if staged_kv else (16, 32, 64, 128, 256)
    key_choices = (32, 64, 128, 256, 512) if staged_kv else (32, 64, 128)
    if block_queries not in query_choices or block_keys not in key_choices:
        raise ValueError("unsupported query or KV tile for the selected layout")
    if reuse_value_sums and (paged is None or not pv_int8):
        raise ValueError("value sums are used only by paged attention with INT8 PV")
    if output_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("the output must have FP16, BF16 or FP32 dtype")
    if keys_per_split is None:
        keys_per_split = 1024 if queries <= 4 else triton.cdiv(keys, block_keys) * block_keys
    if keys_per_split < block_keys or keys_per_split % block_keys:
        raise ValueError("keys_per_split must be a positive multiple of block_keys")
    splits = triton.cdiv(keys, keys_per_split)
    if prefill_accumulator in ('fixed-probe', 'guarded') and splits != 1:
        raise ValueError('fixed-anchor Prefill requires a single KV segment')
    query_width, value_width = q.width, v.width
    shape = (*q.codes.shape[:-1], value_width)
    if out is None:
        out = torch.empty(shape, device=device, dtype=output_dtype)
    elif (out.shape != shape or out.dtype != output_dtype or out.device != device or not out.is_contiguous()):
        raise ValueError("out must match the requested shape, dtype, device and row-major layout")
    output_rows = out.numel() // value_width
    if output_rows == 0:
        return out

    kernels = family_kernels(__package__, device)
    on_npu = device.type == "npu"
    headwise = value_head_scales is not None
    mixed_shape = (batch, heads, kv_heads, queries) == (1, 16, 2, 8192)
    if (
        on_npu and paged is not None and not staged_kv and not ordered_pages and not reuse_value_sums and not fold_value_scale
        and num_stages is None and query_head_group == 1
        and causal and (headwise or (not log2 and pv_int8))
        and q.bits == 8 and q.width == v.width == 128 and output_dtype in (torch.float16, torch.bfloat16)
        and mixed_shape and (8192 <= keys <= 32768 if headwise else keys == 32768)
        and q.codes.shape[0] == queries and splits == 1 and out.data_ptr() % 64 == 0
        and block_queries == 64 and block_keys == k.codes.shape[1] == 128
        and (softmax_scale is None or softmax_scale == 128 ** -0.5)
        and torch.npu.get_device_name(device) == "Ascend910_9382"
    ):
        from lowbit_ops.backends.ascend_910c.attention_ascend import npu_paged_prefill

        table, lengths, offsets = paged
        # Keep invalid 64-bit page IDs from wrapping before the mixed kernel.
        if table.dtype == torch.int64:
            valid = (table >= 0) & (table < k.codes.shape[0])
            table = torch.where(valid, table, -1).to(torch.int32)
        if lengths.dtype == torch.int64:
            lengths = lengths.clamp(0, keys).to(torch.int32)
        if offsets.dtype == torch.int64:
            offsets = offsets.clamp(-1, q.codes.shape[0] + 1).to(torch.int32)
        if k.codes.shape[0] > triton.cdiv(keys, block_keys) * batch:
            from lowbit_ops.ops.attention.cache import materialize_active_kv

            q, k, v, table = materialize_active_kv(q, k, v, table, lengths, keys)
        return npu_paged_prefill(q, k, v, table, lengths, offsets, queries, keys, out,
                                 value_head_scales=value_head_scales, pv_int8=pv_int8, log2=log2,
                                 running_max=running_max, paired_pv=paired_pv, carry_pv=carry_pv)
    if headwise and not fold_value_scale:
        raise ValueError("fixed value head scales require the Ascend910_9382 Q64xK128 long prefill path")
    if on_npu and paged is None and q.bits == 4:
        # Match the NPU packed load tiles while retaining the original scale and output width.
        q, k, v = (_pad_dense_packed_rows(rows) for rows in (q, k, v))
    target, out_stride = out, v.width
    if on_npu:
        # Store complete 64-byte blocks so adjacent programs cannot overlap a tail write.
        alignment = 64 // out.element_size()
        out_stride = triton.cdiv(v.width, alignment) * alignment
        if out_stride != value_width or out.data_ptr() % 64:
            target = torch.empty((output_rows, out_stride), device=device, dtype=output_dtype)

    partial = row_max = row_sum = target
    partial_stride = out_stride
    merge_queries = 1 if paged is not None else queries
    if splits > 1:
        partial_stride = triton.cdiv(v.width, 16) * 16 if on_npu else v.width
        partial = torch.empty((output_rows // merge_queries, splits, merge_queries, partial_stride),
                              device=device, dtype=torch.float32)
        row_max = torch.empty(partial.shape[:-1], device=device, dtype=torch.float32)
        row_sum = torch.empty_like(row_max)

    scale = query_width ** -0.5 if softmax_scale is None else softmax_scale
    scale_log2 = scale * math.log2(math.e)
    block_d = max(32, triton.next_power_of_2(q.width))
    block_v = max(32, triton.next_power_of_2(v.width))
    group_decode = grouped_decode and queries == 1 and heads > kv_heads
    grid_rows = heads // kv_heads if group_decode else queries * query_head_group
    grid_heads = batch * (kv_heads if group_decode else heads // query_head_group)
    if paged is None:
        table, lengths, offsets = (q.codes,) * 3
        pages = page_size = table_stride = total_query_tokens = 0
    else:
        table, lengths, offsets = paged
        pages, page_size = k.codes.shape[:2]
        table_stride = table.stride(0)
        total_query_tokens = q.codes.shape[0]
    # Keep the INT8 dot products on the vector cores for the measured long decode layout.
    vector_decode = (on_npu and group_decode and q.bits == 8 and pv_int8 and not log2
                     and not reuse_value_sums and not ordered_pages and heads == 16 and kv_heads == 2
                     and q.width == v.width == 128 and page_size == 128 and block_queries == 16
                     and block_keys == 32 and keys_per_split == 512 and keys >= 32768)
    if vector_decode:
        block_queries = 4
    value_sums = row_sum
    direct_nibbles = on_npu
    if reuse_value_sums:
        tiles = triton.cdiv(keys, block_keys)
        value_sums = torch.empty((batch * kv_heads, tiles, v.width), dtype=torch.int32, device=device)
        kernels._paged_value_sums[(tiles, batch * kv_heads, 1)](
            v.codes, table, lengths, value_sums, keys, kv_heads, v.width, v.codes.shape[-1],
            q.bits == 4, page_size, pages, v.codes.stride(0), table_stride, tiles, block_keys, block_v,
            direct_nibbles, num_warps=4,
        )

    k_scales, v_scales = k.scales, v.scales
    head_major_scales = (on_npu and paged is not None and not ordered_pages and q.bits == 8 and pv_int8
                         and queries >= 1024 and kv_heads > 1 and block_queries == 64
                         and page_size == block_keys == 128)
    if head_major_scales:
        # Read each head's scale tile contiguously on the wide prefill path.
        k_scales = k_scales.transpose(1, 2).contiguous()
        v_scales = v_scales.transpose(1, 2).contiguous()
    if fold_value_scale:
        v_scales = value_head_scales

    page_tiles = (device.type == "cuda" and transpose_value_pages and page_size % block_keys == 0
                  and q.width == block_d and v.width == block_v)
    value_codes = v.codes
    load_transposed_values = transpose_value_pages or v.page_transposed
    if transpose_value_pages:
        value_pages = v.codes.permute(0, 2, 3, 1)
        if page_tiles:
            # Cast each page once before the tiled FP16 PV loop consumes it.
            value_codes = value_pages.to(dtype=torch.float16, memory_format=torch.contiguous_format)
        else:
            value_codes = value_pages.contiguous()
    k_tme_desc = v_tme_desc = q_tme_desc = None
    tme_prefill = queries > 1 and splits == 1 and block_queries == 32
    tme_decode = group_decode and block_queries == 16 and keys_per_split == 512
    if (musa_tme and device.type == "musa" and paged is not None and causal
            and q.bits == 8 and not pv_int8 and not log2 and not ordered_pages and not transpose_value_pages
            and not fold_value_scale and (not v.page_transposed or tme_prefill)
            and (tme_prefill or tme_decode) and page_size == block_keys == 64
            and query_width == value_width == 128 and num_warps == 4 and query_head_group == 1):
        from lowbit_ops.backends.mthreads_s5000.attention_tme import _musa_kv_descriptors

        k_tme_desc, v_tme_desc, value_codes = _musa_kv_descriptors(
            k.codes, value_codes, v_scales, dequantize_v=tme_prefill, value_transposed=v.page_transposed,
        )
        if v_tme_desc is not None:
            load_transposed_values = False
    if (tme_prefill and k_tme_desc is not None and q.codes.is_contiguous()
            and total_query_tokens % block_queries == 0 and q.codes.data_ptr() % 16 == 0):
        from triton.tools.tensor_descriptor import TensorDescriptor

        row_width = heads * query_width
        q_tme_desc = TensorDescriptor(q.codes, [total_query_tokens, row_width], [row_width, 1],
                                      [block_queries, query_width])
    query_data, query_scales = q.codes, q.scales
    key_codes = k.codes
    staged_capacity = 0
    packed_query = staged_kv and (query_head_group > 1 or prefill_affine_query)
    if staged_kv:
        from lowbit_ops.ops.attention.prefill_layout import stage_prefill_pages

        key_codes, value_codes, k_scales, staged_capacity = stage_prefill_pages(
            k, v, table, lengths, keys, block_keys, tiled_values=prefill_value_tiled,
            row_major_values=prefill_row_major_value,
        )
        if packed_query:
            groups = heads // query_head_group
            query_data = q.codes.view(total_query_tokens, groups, query_head_group, query_width)
            query_data = query_data.permute(1, 0, 2, 3).contiguous()
            query_scales = q.scales.view(total_query_tokens, groups, query_head_group)
            query_scales = query_scales.permute(1, 0, 2).contiguous()
        if prefill_layout == 'staged-tme':
            from triton.tools.tensor_descriptor import TensorDescriptor

            k_tme_desc = TensorDescriptor(key_codes, list(key_codes.shape), list(key_codes.stride()),
                                          [block_keys, query_width])
            v_tme_desc = TensorDescriptor(value_codes, list(value_codes.shape), list(value_codes.stride()),
                                          [value_width, block_keys])
            if not packed_query and q.codes.is_contiguous() and total_query_tokens % block_queries == 0:
                row_width = heads * query_width
                q_tme_desc = TensorDescriptor(q.codes, [total_query_tokens, row_width], [row_width, 1],
                                              [block_queries, query_width])
    stages = num_stages if num_stages is not None else (1 if k_tme_desc is not None or block_queries >= 128 else 2)
    options = {"num_warps": num_warps, "num_stages": stages}
    if prefill_pipeline:
        options.update(enable_dynamic_cv_pipeline=True)
    grid = (triton.cdiv(grid_rows, block_queries), grid_heads, splits)
    launch = kernels._attention[grid]
    operands = (
        query_data, key_codes, value_codes, query_scales, k_scales, v_scales, partial, row_max, row_sum,
        table, lengths, offsets, value_sums,
        queries, keys, heads, kv_heads, q.width, v.width, q.codes.shape[-1], v.codes.shape[-1], partial_stride,
        scale_log2, causal, start, q.bits == 4, log2, pv_int8, group_decode,
        paged is not None, page_size, pages, table_stride,
        key_codes.stride(0), value_codes.stride(0), k_scales.stride(0), v_scales.stride(0),
        total_query_tokens, splits, keys_per_split,
        block_queries, block_keys, block_d, block_v, reuse_value_sums, ordered_pages, direct_nibbles, vector_decode,
        head_major_scales, fold_value_scale, load_transposed_values, page_tiles, query_head_group,
        k_tme_desc, v_tme_desc, k_tme_desc is not None, q_tme_desc, q_tme_desc is not None,
        staged_kv, staged_capacity, packed_query, prefill_layout == 'staged-reverse',
        prefill_value_tiled, prefill_split_causal, prefill_accumulator == 'outer',
    )
    if prefill_accumulator == 'guarded':
        flag_stride = 16 if on_npu else 1
        flags = torch.empty((grid[0], grid[1], flag_stride), dtype=torch.int32, device=device)
        full = None
        if prefill_full_prefix:
            from lowbit_ops.ops.attention.prefill_layout import complete_geometry

            full = complete_geometry(table, lengths, offsets, keys, queries, page_size, pages)
        launch(*operands, True, flags, 1, flag_stride, prefill_block_io, full, prefill_full_prefix,
               ROW_MAJOR_VALUE=prefill_row_major_value, AFFINE_QUERY=prefill_affine_query, **options)
        launch(*operands, False, flags, 2, flag_stride, prefill_block_io,
               ROW_MAJOR_VALUE=prefill_row_major_value, AFFINE_QUERY=prefill_affine_query, **options)
        if prefill_resources is not None:
            prefill_resources["guard_flags"] = flags
    else:
        launch(*operands, prefill_accumulator == 'fixed-probe', None, 0, 1, prefill_block_io,
               ROW_MAJOR_VALUE=prefill_row_major_value, AFFINE_QUERY=prefill_affine_query, **options)
    if splits > 1:
        for first_row, programs in program_ranges(output_rows, on_npu):
            kernels._merge_attention[(programs, 1, 1)](
                partial, row_max, row_sum, target, first_row, merge_queries, v.width, partial_stride, out_stride,
                splits, triton.next_power_of_2(splits), block_v, log2,
            )
    if target is not out:
        out.view(output_rows, value_width).copy_(target[:, :value_width])
    return out
