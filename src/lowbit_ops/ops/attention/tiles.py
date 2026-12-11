"""Page addressing and tile loads shared by both Attention families."""
import triton
import triton.language as tl
from lowbit_ops.quantization.kernel_utils import load_codes, load_packed_matrix


@triton.jit
def _paged_location(tables_ptr, batch, kv_head, start, key, seq_len, PAGE_SIZE: tl.constexpr,
                    PAGES: tl.constexpr, TABLE_STRIDE: tl.constexpr, KV_HEADS: tl.constexpr, BLOCK_K: tl.constexpr):
    valid = key < seq_len
    if PAGE_SIZE % BLOCK_K == 0:
        page = tl.load(tables_ptr + batch * TABLE_STRIDE + start // PAGE_SIZE)
        # All keys in this tile belong to the same page. Keep lane offsets affine.
        slot = start % PAGE_SIZE + tl.arange(0, BLOCK_K)
    else:
        page = tl.load(tables_ptr + batch * TABLE_STRIDE + key // PAGE_SIZE, mask=valid, other=-1)
        slot = key % PAGE_SIZE
    valid = valid & (page >= 0) & (page < PAGES)
    in_page = slot * KV_HEADS + kv_head % KV_HEADS
    return page.to(tl.int64), in_page, valid


@triton.jit
def _load_value_tile(ptr, row, value_dim, valid, WIDTH: tl.constexpr, STRIDE: tl.constexpr,
                     BLOCK: tl.constexpr, PACKED: tl.constexpr, DIRECT_NIBBLES: tl.constexpr):
    if PACKED:
        codes = load_packed_matrix(ptr, row, valid, WIDTH, STRIDE, BLOCK, DIRECT_NIBBLES)
    else:
        codes = load_codes(ptr, row[:, None], value_dim[None, :], valid[:, None] & (value_dim[None, :] < WIDTH),
                           STRIDE, False, True)
    return codes.to(tl.int8)


@triton.jit
def _load_page_tile(ptr, offset, slot, PAGE: tl.constexpr, WIDTH: tl.constexpr,
                    KEY_STRIDE: tl.constexpr, BLOCK_K: tl.constexpr, TRANSPOSED: tl.constexpr):
    if TRANSPOSED:
        tile = tl.make_block_ptr(ptr + offset, (PAGE, WIDTH), (1, PAGE),
                                 (slot, 0), (BLOCK_K, WIDTH), (0, 1))
    else:
        tile = tl.make_block_ptr(ptr + offset, (PAGE, WIDTH), (KEY_STRIDE, 1),
                                 (slot, 0), (BLOCK_K, WIDTH), (1, 0))
    return tl.load(tile)


@triton.jit
def _staged_value(ptr, descriptor, kv_head, start, CAPACITY: tl.constexpr, WIDTH: tl.constexpr,
                  BLOCK_K: tl.constexpr, TILED_VALUE: tl.constexpr, MUSA_TME: tl.constexpr,
                  ROW_MAJOR_VALUE: tl.constexpr):
    if ROW_MAJOR_VALUE:
        return _load_page_tile(ptr, kv_head * CAPACITY * WIDTH, start, CAPACITY,
                               WIDTH, WIDTH, BLOCK_K, False)
    elif TILED_VALUE:
        tile = kv_head * (CAPACITY // BLOCK_K) + start // BLOCK_K
        if MUSA_TME:
            return tl.trans(descriptor.load([tile * WIDTH, 0]))
        else:
            return _load_page_tile(ptr, tile * WIDTH * BLOCK_K, 0, BLOCK_K, WIDTH, 1, BLOCK_K, True)
    elif MUSA_TME:
        return tl.trans(descriptor.load([kv_head * WIDTH, start]))
    else:
        return _load_page_tile(ptr, kv_head * WIDTH * CAPACITY, start, CAPACITY, WIDTH, 1, BLOCK_K, True)
