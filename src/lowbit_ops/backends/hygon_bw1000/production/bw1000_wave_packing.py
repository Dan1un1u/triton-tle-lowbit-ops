"""Stage paged KV directly in the BW1000 matrix-fragment layout."""

import torch
import triton
import triton.language as tl

from lowbit_ops.backends.hygon_bw1000.prefill_qkv import MatrixKeyPages, key_fragment_offset, value_fragment_offset


@triton.jit
def _pair_matrix_fragments(offset, ITEMS: tl.constexpr):
    word = offset // ITEMS
    paired_word = (word // 128) * 128 + (word % 64) * 2 + (word // 64) % 2
    return paired_word * ITEMS + offset % ITEMS


@triton.jit
def _pack_kv(
    K, V, KS, VS, Table, Lengths, KOut, VOut, KSOut, VSOut,
    KEYS: tl.constexpr, PAGES: tl.constexpr, K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr,
    KS_STRIDE: tl.constexpr, VS_STRIDE: tl.constexpr, ROW_TILE: tl.constexpr,
    PERMUTED_KEYS: tl.constexpr, TRANSPOSE_SCALES: tl.constexpr, V_TRANSPOSED: tl.constexpr,
    VALUE_MMAC_LAYOUT: tl.constexpr, KEY_MMAC_LAYOUT: tl.constexpr, COMPRESSED_VALUE: tl.constexpr,
    PAIRED_KEY: tl.constexpr, PAIRED_VALUE: tl.constexpr,
):
    start = tl.program_id(0) * ROW_TILE
    head = tl.program_id(1)
    page = tl.load(Table + start // 64)
    page_valid = (page >= 0) & (page < PAGES)
    page = tl.where(page_valid, page, 0).to(tl.int64)
    token = start + tl.arange(0, ROW_TILE)
    slot = token % 64
    col = tl.arange(0, 128)
    valid = page_valid & (token < tl.load(Lengths))
    row = slot * 4 + head
    if KEY_MMAC_LAYOUT:
        k_offset = key_fragment_offset(slot[:, None], head, col[None, :])
    else:
        k_offset = row[:, None] * 128 + col[None, :]
    key = tl.load(K + page * K_STRIDE + k_offset, valid[:, None], 0)
    if VALUE_MMAC_LAYOUT:
        v_offset = value_fragment_offset(slot[:, None], head, col[None, :])
    elif V_TRANSPOSED:
        v_offset = (head * 128 + col[None, :]) * 64 + slot[:, None]
    else:
        v_offset = row[:, None] * 128 + col[None, :]
    value = tl.load(V + page * V_STRIDE + v_offset, valid[:, None], 0)
    k_scale = tl.load(KS + page * KS_STRIDE + row, valid, -1.0)
    v_scale = tl.load(VS + page * VS_STRIDE + row, valid, 0.0)
    fragment = head * (KEYS // 16) + token // 16
    key_index = token % 16
    destination_key = key_index % 4 * 4 + key_index // 4 if PERMUTED_KEYS else key_index

    # K native order [head, key tile, depth tile, depth group, physical key, depth lane].
    depth_group = col // 8
    k_dest = (fragment[:, None] * 16 + depth_group[None, :]) * 128
    k_dest += destination_key[:, None] * 8 + col[None, :] % 8
    if PAIRED_KEY:
        k_dest = _pair_matrix_fragments(k_dest, 8)
    tl.store(KOut + k_dest, key)

    # V native order [head, key tile, output tile, key group, output lane, key lane].
    v_tile = fragment[:, None] * 8 + col[None, :] // 16
    v_dest = (v_tile * 4 + key_index[:, None] // 4) * 64
    v_dest += (col[None, :] % 16) * 4 + key_index[:, None] % 4
    if PAIRED_VALUE:
        v_dest = _pair_matrix_fragments(v_dest, 4)
    if COMPRESSED_VALUE:
        tl.store(VOut + v_dest, value)
        tl.store(VSOut + fragment * 16 + key_index, v_scale)
    else:
        tl.store(VOut + v_dest, (value.to(tl.float32) * v_scale[:, None]).to(tl.float16))
    scale_index = key_index % 4 * 4 + key_index // 4 if TRANSPOSE_SCALES else key_index
    tl.store(KSOut + fragment * 16 + scale_index, k_scale)


@triton.jit
def _pack_q(Q, QS, QOut, QSOut, TOKENS: tl.constexpr, ROW_TILE: tl.constexpr):
    row = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    col = tl.arange(0, 128)
    token, head = row // 32, row % 32
    dest = (head // 8 * TOKENS + token) * 8 + head % 8
    q = tl.load(Q + row[:, None] * 128 + col[None, :])
    qs = tl.load(QS + row)
    tl.store(QOut + dest[:, None] * 128 + col[None, :], q)
    tl.store(QSOut + dest, qs)


def pack_wave_pages(q, k, v, table, lengths, keys, *, permuted_keys, transpose_scales,
                    row_tile=32, pack_queries=16, value_mmac_layout=False, compressed_values=False,
                    paired_key=False, paired_value=False, token_major_query=False):
    tokens, heads, width = q.codes.shape
    if (heads, width) != (32, 128) or table.shape[0] != 1 or keys % 64:
        raise ValueError("The BW1000 native prefill packing expects one sequence and page-aligned 128-wide heads")
    pages = k.codes.shape[0]
    if compressed_values and paired_value:
        raise ValueError("Paired V fragments use the staged FP16 layout")
    if (k.codes.shape[1:] != (64, 4, 128) or v.codes.shape != k.codes.shape
            or q.bits != 8 or k.bits != 8 or v.bits != 8 or k.page_head_major
            or k.page_transposed or (value_mmac_layout and (v.page_transposed or v.page_head_major))
            or not q.codes.is_contiguous() or not q.scales.is_contiguous()):
        raise ValueError("The BW1000 native prefill packing expects slot-major INT8 K and V pages")
    device = q.codes.device
    if token_major_query:
        q_codes, q_scales = q.codes, q.scales
    else:
        q_codes = torch.empty((4, tokens, 8, 128), dtype=torch.int8, device=device)
        q_scales = torch.empty((4, tokens, 8), dtype=torch.float32, device=device)
        _pack_q[(tokens * heads // pack_queries,)](q.codes, q.scales, q_codes, q_scales, tokens, pack_queries,
                                                  num_warps=4)
    k_codes = torch.empty((4, keys // 16, 4, 4, 16, 8), dtype=torch.int8, device=device)
    k_scales = torch.empty(4 * keys, dtype=torch.float32, device=device)
    if compressed_values:
        value_bytes = 4 * keys * 128
        values = torch.empty(value_bytes + 4 * keys * 4, dtype=torch.int8, device=device)
        value_scales = values[value_bytes:].view(torch.float32)
    else:
        values = torch.empty((4, keys // 16, 8, 4, 16, 4), dtype=torch.float16, device=device)
        value_scales = k_scales
    _pack_kv[(keys // row_tile, 4)](
        k.codes, v.codes, k.scales, v.scales, table, lengths, k_codes, values, k_scales, value_scales,
        keys, pages, k.codes.stride(0), v.codes.stride(0), k.scales.stride(0), v.scales.stride(0),
        row_tile, permuted_keys, transpose_scales, v.page_transposed, value_mmac_layout,
        isinstance(k, MatrixKeyPages), compressed_values, paired_key, paired_value,
        num_warps=4, enable_fp_fusion=False,
    )
    return q_codes, q_scales, k_codes, k_scales, values
