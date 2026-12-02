"""Prepare the existing paged K, FixPipe scale and PV layouts in one pass."""
import torch
import triton
import triton.language as tl


@triton.jit
def prepare_page_tiles(
    key, key_scale, value, table, key_out, scale_out, words_out, value_fp16, value_bf16, descriptors, value_head_scales, mapped_table,
    PHYSICAL: tl.constexpr, LOGICAL: tl.constexpr, HEADS: tl.constexpr,
    K_PAGE: tl.constexpr, K_ROW: tl.constexpr, K_HEAD: tl.constexpr,
    KS_PAGE: tl.constexpr, KS_ROW: tl.constexpr, KS_HEAD: tl.constexpr,
    V_PAGE: tl.constexpr, V_ROW: tl.constexpr, V_HEAD: tl.constexpr, TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile == 0:
        pair = tl.arange(0, 128)
        p0 = tl.load(table + 2 * pair)
        p1 = tl.load(table + 2 * pair + 1)
        valid0 = (p0 >= 0) & (p0 < PHYSICAL)
        valid1 = (p1 >= 0) & (p1 < PHYSICAL)
        logical0 = 2 * pair
        logical1 = logical0 + 1
        tl.store(mapped_table + logical0, tl.where(valid0, logical0, -1))
        tl.store(mapped_table + logical1, tl.where(valid1, logical1, -1))
        p0 = tl.where(valid0, logical0, 0)
        p1 = tl.where(valid1, logical1, 0)
        word = p0 | (p1 << 8) | (valid0.to(tl.int32) << 16) | (valid1.to(tl.int32) << 17)
        tl.store(descriptors + pair, word)
        # The first valid page suffices to test whether a causal prefix has any key.
        first_in_pair = tl.where(valid0, 2 * pair, tl.where(valid1, 2 * pair + 1, 256))
        tl.store(descriptors + 130, tl.min(first_in_pair, axis=0))
        head = tl.arange(0, 2)
        scale_bits = tl.load(value_head_scales + head).to(tl.int32, bitcast=True)
        tl.store(descriptors + 128 + head, scale_bits)
    tiles_per_page: tl.constexpr = 128 // TILE
    key_tiles: tl.constexpr = LOGICAL * HEADS * tiles_per_page
    col = tl.arange(0, 128)
    rows = (tile % tiles_per_page) * TILE + tl.arange(0, TILE)
    if tile < key_tiles:
        logical_page = tile // (HEADS * tiles_per_page)
        head = (tile // tiles_per_page) % HEADS
        physical_page = tl.load(table + logical_page).to(tl.int64)
        valid = (physical_page >= 0) & (physical_page < PHYSICAL)
        if valid:
            indices = physical_page * K_PAGE + rows * K_ROW + head * K_HEAD
            tile_key = tl.load(key + indices[:, None] + col[None, :])
            scale = tl.load(key_scale + physical_page * KS_PAGE + rows * KS_ROW + head * KS_HEAD)
        else:
            tile_key = tl.full((TILE, 128), 0, tl.int8)
            scale = tl.full((TILE,), 1.0, tl.float32)
        output_rows = (logical_page * HEADS + head) * 128 + rows
        tl.store(key_out + output_rows[:, None] * 128 + col[None, :], tile_key)
        tl.store(scale_out + output_rows, scale)
        encoding = (scale * (1.0 / 64)).to(tl.int32, bitcast=True) & -8192
        words = tl.join(encoding, tl.full((TILE,), 0, tl.int32))
        tl.store(words_out + output_rows[:, None] * 2 + tl.arange(0, 2)[None, :], words)
    else:
        value_tile = (tile - key_tiles) // tiles_per_page
        logical_page, head = value_tile % LOGICAL, value_tile // LOGICAL
        physical_page = tl.load(table + logical_page).to(tl.int64)
        valid = (physical_page >= 0) & (physical_page < PHYSICAL)
        if valid:
            indices = physical_page * V_PAGE + rows * V_ROW + head * V_HEAD
            tile_value = tl.load(value + indices[:, None] + col[None, :])
        else:
            tile_value = tl.full((TILE, 128), 0, tl.int8)
        offsets = (value_tile * 128 + rows[:, None]) * 128 + col[None, :]
        tl.store(value_fp16 + offsets, tile_value.to(tl.float16))
        tl.store(value_bf16 + offsets, tile_value.to(tl.bfloat16))


def buffers(key, table):
    _, page_size, heads, width = key.codes.shape
    pages = n = table.shape[1]
    device = key.codes.device
    key_shape = (pages, heads, page_size, width)
    value_shape = (1, heads, n // 2, 2 * page_size, width)
    return (torch.empty(key_shape, dtype=torch.int8, device=device),
            torch.empty(key_shape[:-1], dtype=torch.float32, device=device),
            torch.empty((2 * pages * heads * page_size,), dtype=torch.int32, device=device),
            torch.empty(value_shape, dtype=torch.float16, device=device),
            torch.empty(value_shape, dtype=torch.bfloat16, device=device))


def run(key, value, table, output, tile, descriptors, value_head_scales, mapped_table):
    k, v, scale = key.codes, value.codes, key.scales
    pages, _, heads, _ = k.shape
    logical = table.shape[1]
    assert k.shape == v.shape and k.shape[1:] == (128, 2, 128) and key.bits == value.bits == 8
    assert k.stride(-1) == v.stride(-1) == 1 and scale.dtype == torch.float32
    assert table.shape == (1, 256) and table.is_contiguous()
    assert descriptors.shape == (136,) and descriptors.dtype == torch.int32
    assert value_head_scales.dtype == torch.float32 and value_head_scales.numel() == 2
    assert value_head_scales.is_contiguous()
    assert pages > 0 and mapped_table.shape == table.shape and mapped_table.dtype == torch.int32
    assert mapped_table.is_contiguous() and table.dtype == torch.int32
    grid = ((2 * logical) * heads * (128 // tile),)
    prepare_page_tiles[grid](k, scale, v, table, *output, descriptors, value_head_scales, mapped_table, pages, logical, heads,
                             *k.stride()[:3], *scale.stride(), *v.stride()[:3], tile,
                             num_warps=4, multibuffer=False)
