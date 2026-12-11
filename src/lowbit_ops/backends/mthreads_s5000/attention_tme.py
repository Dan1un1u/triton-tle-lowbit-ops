"""S5000 TME descriptors and value staging for paged Attention."""
import torch
import triton
import triton.language as tl


@triton.jit
def _musa_prefill_stage_values(
    codes, scales, dest, ROWS: tl.constexpr, PAGE_ROWS: tl.constexpr,
    CODE_PAGE: tl.constexpr, SCALE_PAGE: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr,
    TRANSPOSED_HEADS: tl.constexpr = 0,
):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    column = tl.arange(0, WIDTH)
    page, slot = row // PAGE_ROWS, row % PAGE_ROWS
    if TRANSPOSED_HEADS:
        page_size: tl.constexpr = PAGE_ROWS // TRANSPOSED_HEADS
        head, token = slot % TRANSPOSED_HEADS, slot // TRANSPOSED_HEADS
        source = (page * CODE_PAGE + head * WIDTH * page_size + token)[:, None] + column[None, :] * page_size
    else:
        source = (page * CODE_PAGE + slot * WIDTH)[:, None] + column[None, :]
    value = tl.load(codes + source, row[:, None] < ROWS, 0).to(tl.float32)
    scale = tl.load(scales + page * SCALE_PAGE + slot, row < ROWS, 0)
    tl.store(dest + row[:, None] * WIDTH + column[None, :], value * scale[:, None], row[:, None] < ROWS)


def _musa_kv_descriptors(k_codes, v_codes, v_scales, *, dequantize_v, value_transposed=False):
    if any(codes.data_ptr() % 16 or codes.stride(0) % codes.stride(1) for codes in (k_codes, v_codes)):
        return None, None, v_codes

    from triton.tools.tensor_descriptor import TensorDescriptor

    staged_v = v_codes
    if dequantize_v:
        # Apply V's per-row scale once before the FP16 PV loop in prefill.
        pages, slots, heads, width = v_codes.shape
        page_rows = slots * heads
        rows = pages * page_rows
        staged_v = torch.empty(v_codes.shape, dtype=torch.float16, device=v_codes.device)
        _musa_prefill_stage_values[(triton.cdiv(rows, 16),)](
            v_codes, v_scales, staged_v, rows, page_rows, v_codes.stride(0), v_scales.stride(0), width, 16,
            TRANSPOSED_HEADS=heads if value_transposed else 0, num_warps=4,
        )
    descriptors = []
    for codes in (k_codes, staged_v):
        pages, slots, heads, width = codes.shape
        row_width = heads * width
        page_rows = codes.stride(0) // row_width
        # Flatten the page stride into physical rows so the descriptor skips the per-page scale storage.
        physical_rows = (pages - 1) * page_rows + slots
        descriptors.append(TensorDescriptor(codes, [physical_rows, row_width], [row_width, 1], [slots, width]))
    return *descriptors, staged_v
