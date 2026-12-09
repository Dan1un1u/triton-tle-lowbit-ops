"""Row quantization and slot writes for a resident paged KV cache."""

import torch
import triton
import triton.language as tl
from triton.experimental.tle import language as tle

from lowbit_ops.quantization.kernel_utils import load_packed_matrix, program_ranges
from lowbit_ops.quantization.tensors import QuantizedRows, paged_cache_shape


@triton.jit
def _round_and_clamp(value, scale, QMAX: tl.constexpr):
    scaled = tl.div_rn(value, scale)
    lower = tl.floor(scaled)
    fraction = scaled - lower
    increment = (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
    return tl.maximum(tl.minimum(lower + increment.to(tl.float32), QMAX), -QMAX).to(tl.int8)


@triton.jit
def _quantize_token_row(
    source, codes, scales, token, head, slot, HEADS: tl.constexpr, WIDTH: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr, STORAGE_WIDTH: tl.constexpr,
    SLOT_COUNT: tl.constexpr, PACKED: tl.constexpr, PAGED: tl.constexpr, BLOCK: tl.constexpr,
    PAGE_SIZE: tl.constexpr, CODE_PAGE_STRIDE: tl.constexpr, SCALE_PAGE_STRIDE: tl.constexpr,
    VECTOR_SCALE_DIVISION: tl.constexpr, head_scales=None, PAGE_TRANSPOSED: tl.constexpr = False,
    PAGE_HEAD_MAJOR: tl.constexpr = False,
):
    active = (slot >= 0) & (slot < SLOT_COUNT)
    base = source + token * TOKEN_STRIDE + head * HEAD_STRIDE
    qmax: tl.constexpr = 7.0 if PACKED else 127.0
    if PACKED:
        byte = tl.arange(0, BLOCK // 2)
        column = 2 * byte
        even = tle.load(base + column, mask=active & (column < WIDTH), other=0, is_async=False).to(tl.float32)
        odd = tle.load(base + column + 1, mask=active & (column + 1 < WIDTH), other=0, is_async=False).to(tl.float32)
        magnitudes = tl.maximum(tl.abs(even), tl.abs(odd))
    else:
        dim = tl.arange(0, BLOCK)
        value = tle.load(base + dim, mask=active & (dim < WIDTH), other=0, is_async=False).to(tl.float32)
        magnitudes = tl.abs(value)
    if head_scales is None:
        maximum = tl.max(magnitudes, axis=0)
        if VECTOR_SCALE_DIVISION:
            # Division by a positive constant preserves the order of magnitudes.
            row_scale = tl.max(tl.div_rn(magnitudes, qmax), axis=0)
        else:
            row_scale = maximum * (1.0 / qmax)
        scale = tl.where(maximum > 0, row_scale, 1.0)
    else:
        scale = tl.load(head_scales + head)
    if PAGED:
        page = slot.to(tl.int64) // PAGE_SIZE
        page_slot = slot % PAGE_SIZE
        in_page = page_slot * HEADS + head
        if PAGE_TRANSPOSED:
            code_offset = page * CODE_PAGE_STRIDE + head * STORAGE_WIDTH * PAGE_SIZE + page_slot
        elif PAGE_HEAD_MAJOR:
            code_offset = page * CODE_PAGE_STRIDE + (head * PAGE_SIZE + page_slot) * STORAGE_WIDTH
        else:
            code_offset = page * CODE_PAGE_STRIDE + in_page * STORAGE_WIDTH
        scale_offset = page * SCALE_PAGE_STRIDE + in_page
    else:
        scale_offset = slot.to(tl.int64) * HEADS + head
        code_offset = scale_offset * STORAGE_WIDTH
    if PACKED:
        low = _round_and_clamp(even, scale, qmax).to(tl.int32) & 15
        high = _round_and_clamp(odd, scale, qmax).to(tl.int32) & 15
        tl.store(codes + code_offset + byte, (low | (high << 4)).to(tl.uint8), active & (byte < STORAGE_WIDTH))
    else:
        quant = _round_and_clamp(value, scale, qmax)
        dim_stride: tl.constexpr = PAGE_SIZE if PAGE_TRANSPOSED else 1
        tl.store(codes + code_offset + dim * dim_stride, quant, active & (dim < WIDTH))
    tl.store(scales + scale_offset, scale, active)


@triton.jit
def _quantize_token_heads(
    source, codes, scales, slots, HEADS: tl.constexpr, WIDTH: tl.constexpr,
    TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr, STORAGE_WIDTH: tl.constexpr,
    SLOT_COUNT: tl.constexpr, PACKED: tl.constexpr, PAGED: tl.constexpr, BLOCK: tl.constexpr,
    PAGE_SIZE: tl.constexpr, CODE_PAGE_STRIDE: tl.constexpr, SCALE_PAGE_STRIDE: tl.constexpr,
    VECTOR_SCALE_DIVISION: tl.constexpr, ROW_START: tl.constexpr, head_scales=None,
    PAGE_TRANSPOSED: tl.constexpr = False, PAGE_HEAD_MAJOR: tl.constexpr = False,
):
    row = tl.program_id(0) + ROW_START
    token, head = row // HEADS, row % HEADS
    if PAGED:
        slot = tl.load(slots + token)
    else:
        slot = token
    _quantize_token_row(
        source, codes, scales, token, head, slot, HEADS, WIDTH, TOKEN_STRIDE, HEAD_STRIDE, STORAGE_WIDTH,
        SLOT_COUNT, PACKED, PAGED, BLOCK, PAGE_SIZE, CODE_PAGE_STRIDE, SCALE_PAGE_STRIDE, VECTOR_SCALE_DIVISION,
        head_scales, PAGE_TRANSPOSED, PAGE_HEAD_MAJOR,
    )


@triton.jit
def _quantize_qkv(
    query, key, value, q_codes, q_scales, k_codes, k_scales, v_codes, v_scales, slots,
    TOKENS: tl.constexpr, Q_HEADS: tl.constexpr, KV_HEADS: tl.constexpr,
    WIDTH: tl.constexpr, V_WIDTH: tl.constexpr, STORAGE: tl.constexpr, V_STORAGE: tl.constexpr,
    Q_TOKEN_STRIDE: tl.constexpr, Q_HEAD_STRIDE: tl.constexpr, K_TOKEN_STRIDE: tl.constexpr,
    K_HEAD_STRIDE: tl.constexpr, V_TOKEN_STRIDE: tl.constexpr, V_HEAD_STRIDE: tl.constexpr,
    PACKED: tl.constexpr, BLOCK: tl.constexpr, V_BLOCK: tl.constexpr,
    SLOTS: tl.constexpr, PAGE_SIZE: tl.constexpr, K_CODE_PAGE: tl.constexpr, K_SCALE_PAGE: tl.constexpr,
    V_CODE_PAGE: tl.constexpr, V_SCALE_PAGE: tl.constexpr,
    VECTOR_SCALE_DIVISION: tl.constexpr, ROW_START: tl.constexpr, value_head_scales=None,
    V_PAGE_TRANSPOSED: tl.constexpr = False, K_HEAD_MAJOR: tl.constexpr = False,
):
    row = tl.program_id(0) + ROW_START
    token, head = row // Q_HEADS, row % Q_HEADS
    _quantize_token_row(query, q_codes, q_scales, token, head, token, Q_HEADS, WIDTH,
                        Q_TOKEN_STRIDE, Q_HEAD_STRIDE, STORAGE, TOKENS, PACKED, False, BLOCK, 1, 0, 0,
                        VECTOR_SCALE_DIVISION)
    if head < KV_HEADS:
        slot = tl.load(slots + token)
        _quantize_token_row(key, k_codes, k_scales, token, head, slot, KV_HEADS, WIDTH,
                            K_TOKEN_STRIDE, K_HEAD_STRIDE, STORAGE, SLOTS, PACKED, True, BLOCK,
                            PAGE_SIZE, K_CODE_PAGE, K_SCALE_PAGE, VECTOR_SCALE_DIVISION,
                            PAGE_HEAD_MAJOR=K_HEAD_MAJOR)
        _quantize_token_row(value, v_codes, v_scales, token, head, slot, KV_HEADS, V_WIDTH,
                            V_TOKEN_STRIDE, V_HEAD_STRIDE, V_STORAGE, SLOTS, PACKED, True, V_BLOCK,
                             PAGE_SIZE, V_CODE_PAGE, V_SCALE_PAGE, VECTOR_SCALE_DIVISION, value_head_scales,
                             V_PAGE_TRANSPOSED)


@triton.jit
def _quantize_query_tile(
    query, codes, scales, ROWS: tl.constexpr, TOKEN_STRIDE: tl.constexpr, HEAD_STRIDE: tl.constexpr,
    HEADS: tl.constexpr, WIDTH: tl.constexpr, ROW_TILE: tl.constexpr, START: tl.constexpr,
):
    row = (tl.program_id(0) + START) * ROW_TILE + tl.arange(0, ROW_TILE)
    column = tl.arange(0, WIDTH)
    base = query + (row // HEADS) * TOKEN_STRIDE + (row % HEADS) * HEAD_STRIDE
    active = row < ROWS
    value = tle.load(base[:, None] + column[None, :], mask=active[:, None], other=0,
                     is_async=False).to(tl.float32)
    maximum = tl.max(tl.abs(value), axis=1)
    scale = tl.where(maximum > 0, tl.div_rn(maximum, 127.0), 1.0)
    result = _round_and_clamp(value, scale[:, None], 127.0)
    tl.store(codes + row[:, None] * WIDTH + column[None, :], result, active[:, None])
    tl.store(scales + row, scale, active)


def allocate_paged_kv(
    pages: int, page_size: int, heads: int, key_width: int, value_width: int, *, bits: int, device,
) -> tuple[QuantizedRows, QuantizedRows]:
    """Allocate an empty cache in the NPU layout [page, slot, KV head, width]."""
    if bits not in (4, 8) or min(pages, page_size, heads, key_width, value_width) < 1:
        raise ValueError("use positive sizes and 4-bit or 8-bit storage")
    if max(key_width, value_width) > 256:
        raise ValueError("head width must be at most 256")
    shape = (pages, page_size, heads)
    dtype = torch.uint8 if bits == 4 else torch.int8
    return tuple(QuantizedRows(
        torch.empty((*shape, (width + 1) // 2 if bits == 4 else width), dtype=dtype, device=device),
        torch.empty(shape, dtype=torch.float32, device=device), width, bits,
    ) for width in (key_width, value_width))


def view_reserved_kv_page(
    storage: torch.Tensor, bits: int, *, transpose: bool = False, head_major: bool = False,
) -> QuantizedRows:
    """Place the packed rows and FP32 scales within each existing native cache page."""
    if (bits not in (4, 8) or storage.ndim != 4 or not storage.is_contiguous()
            or storage.dtype not in (torch.float16, torch.bfloat16) or min(storage.shape) < 1):
        raise ValueError("use a contiguous native FP16/BF16 KV cache and 4-bit or 8-bit storage")
    if (transpose or head_major) and (bits != 8 or (transpose and head_major)):
        raise ValueError("use only one alternative INT8 page layout")
    pages, slots, heads, width = storage.shape
    code_width = (width + 1) // 2 if bits == 4 else width
    byte_count = slots * heads * code_width
    scale_start = (byte_count + 3) // 4 * 4
    scale_end = scale_start + slots * heads * 4
    page_bytes = slots * heads * width * storage.element_size()
    if page_bytes % 4 or storage.storage_offset() * storage.element_size() % 4 or scale_end > page_bytes:
        raise ValueError("native cache pages need aligned room for codes and FP32 scales")
    raw = storage.view(torch.uint8).reshape(pages, page_bytes)
    codes = raw[:, :byte_count]
    if bits == 8:
        codes = codes.view(torch.int8)
    if transpose:
        codes = codes.view(pages, heads, code_width, slots).permute(0, 3, 1, 2)
    elif head_major:
        codes = codes.view(pages, heads, slots, code_width).permute(0, 2, 1, 3)
    else:
        codes = codes.view(pages, slots, heads, code_width)
    scales = raw[:, scale_start:scale_end].view(torch.float32).view(pages, slots, heads)
    return QuantizedRows(codes, scales, width, bits, page_strided=True,
                         page_transposed=transpose, page_head_major=head_major)


def _write_rows(source: torch.Tensor, output: QuantizedRows, slots: torch.Tensor | None, capacity: int,
                head_scales: torch.Tensor | None = None):
    tokens, heads, width = source.shape
    if tokens == 0:
        return
    page_size = 1 if slots is None else output.codes.shape[1]
    on_npu = source.device.type == "npu"
    if (on_npu and slots is not None and output.bits == 8 and output.page_strided
            and not (output.page_transposed or output.page_head_major)
            and (tokens, heads, width, page_size) == (8192, 2, 128, 128)
            and source.dtype in (torch.float16, torch.bfloat16)
            and torch.npu.get_device_name(source.device) == "Ascend910_9382"):
        from lowbit_ops.backends.ascend_910c.cache_ascend import write_rows

        write_rows(source, output, slots, head_scales, tile=32)
        return
    for start, programs in program_ranges(tokens * heads, on_npu):
        _quantize_token_heads[(programs, 1, 1)](
            source, output.codes, output.scales, slots if slots is not None else output.scales,
            heads, width, source.stride(0), source.stride(1), output.codes.shape[-1], capacity,
            output.bits == 4, slots is not None, max(2, triton.next_power_of_2(width)),
            page_size, output.codes.stride(0), output.scales.stride(0), on_npu, start, head_scales,
            PAGE_TRANSPOSED=output.page_transposed, PAGE_HEAD_MAJOR=output.page_head_major, num_warps=4,
        )


def _validate_source(source: torch.Tensor):
    if (source.ndim != 3 or source.stride(-1) != 1 or not source.is_floating_point()
            or not 0 < source.shape[2] <= 256 or source.shape[1] < 1 or source.device.type == "cpu"):
        raise ValueError("use accelerator floats in [tokens, heads, width<=256] layout with contiguous rows")


def quantize_token_heads(source: torch.Tensor, bits: int = 8) -> QuantizedRows:
    """Quantize query tokens with Triton-TLE."""
    _validate_source(source)
    if bits not in (4, 8):
        raise ValueError("use 4-bit or 8-bit storage")
    output = _empty_token_rows(source, bits)
    _write_rows(source, output, None, source.shape[0])
    return output


def _empty_token_rows(source: torch.Tensor, bits: int) -> QuantizedRows:
    width = source.shape[-1]
    storage = (width + 1) // 2 if bits == 4 else width
    return QuantizedRows(
        torch.empty((*source.shape[:2], storage), device=source.device,
                    dtype=torch.uint8 if bits == 4 else torch.int8),
        torch.empty(source.shape[:2], dtype=torch.float32, device=source.device), width, bits,
    )


def write_paged_kv(
    key: torch.Tensor, value: torch.Tensor, slot_mapping: torch.Tensor,
    k_cache: QuantizedRows, v_cache: QuantizedRows, *, value_head_scales: torch.Tensor | None = None,
) -> None:
    """Quantize and append each token to its physical slot. Negative slots are padding."""
    pages, page_size, heads = _validate_cache_write(key, value, slot_mapping, k_cache, v_cache)
    _validate_value_head_scales(value_head_scales, heads, value.device)
    _write_rows(key, k_cache, slot_mapping, pages * page_size)
    _write_rows(value, v_cache, slot_mapping, pages * page_size, value_head_scales)


def _validate_value_head_scales(scales, heads, device):
    if scales is not None and (scales.shape != (heads,) or scales.dtype != torch.float32
                               or scales.device != device or not scales.is_contiguous()):
        raise ValueError("expected one contiguous on-device FP32 scale per value head")


def _validate_cache_write(key, value, slot_mapping, k_cache, v_cache):
    pages, page_size, heads = paged_cache_shape(k_cache, v_cache)
    _validate_source(key)
    _validate_source(value)
    if (key.shape[1:] != (heads, k_cache.width) or value.shape[1:] != (heads, v_cache.width)
            or key.shape[0] != value.shape[0]):
        raise ValueError("K/V input shapes must match cache head counts and widths")
    if (slot_mapping.shape != (key.shape[0],) or slot_mapping.dtype not in (torch.int32, torch.int64)
            or not slot_mapping.is_contiguous()):
        raise ValueError("slot_mapping needs one contiguous integer per token")
    if any(t.device != k_cache.codes.device for t in (key, value, slot_mapping)):
        raise ValueError("inputs, slots and cache must reside on one device")
    return pages, page_size, heads


def quantize_qkv_to_paged(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, slot_mapping: torch.Tensor,
    k_cache: QuantizedRows, v_cache: QuantizedRows, *, value_head_scales: torch.Tensor | None = None,
) -> QuantizedRows:
    """Return quantized Q and append K/V to resident pages.

    Fixed value scales are positive, finite and shared by all pages of the layer.
    Write the scale alongside each code row for readers of the existing cache format.
    """
    pages, page_size, kv_heads = _validate_cache_write(key, value, slot_mapping, k_cache, v_cache)
    _validate_value_head_scales(value_head_scales, kv_heads, value.device)
    _validate_source(query)
    count, heads, width = query.shape
    if (count != key.shape[0] or width != k_cache.width or heads % kv_heads
            or query.device != key.device):
        raise ValueError("Q must match the KV token count, key width, device and whole head groups")

    result = _empty_token_rows(query, k_cache.bits)
    on_npu = query.device.type == "npu"
    capacity = pages * page_size
    if (on_npu and k_cache.bits == 8 and count >= 256 and heads == 16 and width == 128
            and query.dtype in (torch.float16, torch.bfloat16)):
        # Group the contiguous query output rows. K/V writes dispatch using the
        # page layout and guard each contiguous span inside the kernel.
        rows = count * heads
        row_tile = 32
        for start, programs in program_ranges(triton.cdiv(rows, row_tile), on_npu):
            _quantize_query_tile[(programs, 1, 1)](
                query, result.codes, result.scales, rows, query.stride(0), query.stride(1),
                heads, width, row_tile, start, num_warps=4, multibuffer=False,
            )
        _write_rows(key, k_cache, slot_mapping, capacity)
        _write_rows(value, v_cache, slot_mapping, capacity, value_head_scales)
        return result

    for start, programs in program_ranges(count * heads, on_npu):
        _quantize_qkv[(programs, 1, 1)](
            query, key, value, result.codes, result.scales, k_cache.codes, k_cache.scales,
            v_cache.codes, v_cache.scales, slot_mapping,
            count, heads, kv_heads, width, v_cache.width, result.codes.shape[-1], v_cache.codes.shape[-1],
            query.stride(0), query.stride(1), key.stride(0), key.stride(1), value.stride(0), value.stride(1),
            k_cache.bits == 4, max(2, triton.next_power_of_2(width)), max(2, triton.next_power_of_2(v_cache.width)),
            capacity, page_size, k_cache.codes.stride(0), k_cache.scales.stride(0),
            v_cache.codes.stride(0), v_cache.scales.stride(0), on_npu, start, value_head_scales,
            V_PAGE_TRANSPOSED=v_cache.page_transposed, K_HEAD_MAJOR=k_cache.page_head_major, num_warps=4,
        )
    return result


@triton.jit
def _copy_cache_tile(
    source, source_scales, output, output_scales, page, rows, target_rows, active, store_rows,
    WIDTH: tl.constexpr, STORAGE: tl.constexpr, CODE_PAGE: tl.constexpr, SCALE_PAGE: tl.constexpr,
    PACKED: tl.constexpr, BLOCK: tl.constexpr, DIRECT_NIBBLES: tl.constexpr,
):
    columns = tl.arange(0, BLOCK)
    source_rows = page * CODE_PAGE + rows * STORAGE
    if PACKED:
        codes = load_packed_matrix(source, source_rows, active, WIDTH, 1, BLOCK, DIRECT_NIBBLES)
    else:
        codes = tle.load(source + source_rows[:, None] + columns[None, :],
                         mask=active[:, None] & (columns[None, :] < WIDTH), other=0, is_async=False)
    scales = tl.load(source_scales + page * SCALE_PAGE + rows, mask=active, other=0.0)
    tl.store(output + target_rows[:, None] * WIDTH + columns[None, :], codes,
             mask=store_rows[:, None] & (columns[None, :] < WIDTH))
    tl.store(output_scales + target_rows, scales, mask=store_rows)


@triton.jit
def _materialize_kv_pages(
    key, value, key_scales, value_scales, input_table, seq_lengths,
    out_key, out_value, out_key_scales, out_value_scales, output_table,
    LOGICAL_PAGES: tl.constexpr, TABLE_STRIDE: tl.constexpr, PAGE_SIZE: tl.constexpr,
    PHYSICAL_PAGES: tl.constexpr, HEADS: tl.constexpr, MAX_CONTEXT: tl.constexpr,
    K_WIDTH: tl.constexpr, V_WIDTH: tl.constexpr, K_STORAGE: tl.constexpr, V_STORAGE: tl.constexpr,
    K_CODE_PAGE: tl.constexpr, V_CODE_PAGE: tl.constexpr, K_SCALE_PAGE: tl.constexpr, V_SCALE_PAGE: tl.constexpr,
    PACKED: tl.constexpr, ROW_TILE: tl.constexpr, K_BLOCK: tl.constexpr, V_BLOCK: tl.constexpr,
    DIRECT_NIBBLES: tl.constexpr,
):
    target_page = tl.program_id(0)
    row_tile = tl.program_id(1)
    batch, logical_page = target_page // LOGICAL_PAGES, target_page % LOGICAL_PAGES
    physical_page = tl.load(input_table + batch * TABLE_STRIDE + logical_page)
    length = tl.minimum(tl.load(seq_lengths + batch), MAX_CONTEXT)
    first_token = logical_page * PAGE_SIZE
    valid_page = (physical_page >= 0) & (physical_page < PHYSICAL_PAGES) & (first_token < length)
    rows = row_tile * ROW_TILE + tl.arange(0, ROW_TILE)
    store_rows = rows < PAGE_SIZE * HEADS
    active = valid_page & store_rows & (first_token + rows // HEADS < length)
    target_rows = target_page.to(tl.int64) * (PAGE_SIZE * HEADS) + rows
    page = physical_page.to(tl.int64)
    _copy_cache_tile(key, key_scales, out_key, out_key_scales, page, rows, target_rows, active, store_rows,
                     K_WIDTH, K_STORAGE, K_CODE_PAGE, K_SCALE_PAGE, PACKED, K_BLOCK, DIRECT_NIBBLES)
    _copy_cache_tile(value, value_scales, out_value, out_value_scales, page, rows, target_rows, active, store_rows,
                     V_WIDTH, V_STORAGE, V_CODE_PAGE, V_SCALE_PAGE, PACKED, V_BLOCK, DIRECT_NIBBLES)
    if row_tile == 0:
        tl.store(output_table + target_page, tl.where(valid_page, target_page, -1))


@triton.jit
def _unpack_query_rows(
    packed, expanded, ROWS: tl.constexpr, WIDTH: tl.constexpr, STORAGE: tl.constexpr,
    BLOCK: tl.constexpr, ROW_TILE: tl.constexpr, DIRECT_NIBBLES: tl.constexpr,
):
    rows = tl.program_id(0) * ROW_TILE + tl.arange(0, ROW_TILE)
    cols = tl.arange(0, BLOCK)
    codes = load_packed_matrix(packed, rows, rows < ROWS, WIDTH, STORAGE, BLOCK, DIRECT_NIBBLES)
    tl.store(expanded + rows[:, None] * WIDTH + cols[None, :], codes,
             mask=(rows[:, None] < ROWS) & (cols[None, :] < WIDTH))


def materialize_active_kv(q, k, v, table, lengths, max_context):
    """Copy logical pages and widen packed codes for reuse across query tiles."""
    physical_pages, page_size, heads = paged_cache_shape(k, v)
    logical_pages = triton.cdiv(max_context, page_size)
    pages = logical_pages * table.shape[0]
    device = q.codes.device
    key, value = allocate_paged_kv(pages, page_size, heads, k.width, v.width, bits=8, device=device)
    new_table = torch.empty((table.shape[0], logical_pages), device=device, dtype=torch.int32)
    row_tile = 16
    direct_nibbles = device.type == "npu"
    _materialize_kv_pages[(pages, triton.cdiv(page_size * heads, row_tile), 1)](
        k.codes, v.codes, k.scales, v.scales, table, lengths,
        key.codes, value.codes, key.scales, value.scales, new_table,
        logical_pages, table.stride(0), page_size, physical_pages, heads, max_context,
        k.width, v.width, k.codes.shape[-1], v.codes.shape[-1],
        k.codes.stride(0), v.codes.stride(0), k.scales.stride(0), v.scales.stride(0), k.bits == 4,
        row_tile, max(2, triton.next_power_of_2(k.width)), max(2, triton.next_power_of_2(v.width)),
        direct_nibbles, num_warps=4,
    )
    if q.bits == 4:
        codes = torch.empty((*q.codes.shape[:-1], q.width), device=device, dtype=torch.int8)
        count = q.scales.numel()
        if count:
            _unpack_query_rows[(triton.cdiv(count, row_tile), 1, 1)](
                q.codes, codes, count, q.width, q.codes.shape[-1], max(2, triton.next_power_of_2(q.width)), row_tile,
                direct_nibbles, num_warps=4,
            )
        q = QuantizedRows(codes, q.scales, q.width, 8)
    return q, key, value, new_table
