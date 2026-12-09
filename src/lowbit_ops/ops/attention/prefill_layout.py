"""Stage active paged K and V as aligned, head-major Prefill operands."""
import torch
import triton
import triton.language as tl


@triton.jit
def _stage_prefill_pages(
    K, V, KS, VS, Table, Lengths, Key, Value, Scale,
    KEYS: tl.constexpr, CAPACITY: tl.constexpr, WIDTH: tl.constexpr, HEADS: tl.constexpr,
    PAGES: tl.constexpr, PAGE: tl.constexpr, TABLE_STRIDE: tl.constexpr,
    K_STRIDE: tl.constexpr, V_STRIDE: tl.constexpr, KS_STRIDE: tl.constexpr, VS_STRIDE: tl.constexpr,
    V_TRANSPOSED: tl.constexpr, ROWS: tl.constexpr, KV_TILE: tl.constexpr, TILED_VALUE: tl.constexpr,
    ROW_MAJOR_VALUE: tl.constexpr,
):
    begin = tl.program_id(0) * ROWS
    head = tl.program_id(1)
    batch = tl.program_id(2)
    first_page = begin // PAGE
    page = tl.load(Table + batch * TABLE_STRIDE + first_page, first_page * PAGE < KEYS, -1)
    valid_page = (page >= 0) & (page < PAGES)
    page = tl.where(valid_page, page, 0).to(tl.int64)
    local_token = begin % PAGE + tl.arange(0, ROWS)
    token = begin + tl.arange(0, ROWS)
    dim = tl.arange(0, WIDTH)
    valid = valid_page & (token < KEYS) & (token < tl.load(Lengths + batch))
    row = local_token * HEADS + head
    key = tl.load(K + page * K_STRIDE + row[:, None] * WIDTH + dim[None, :], valid[:, None], 0)
    if V_TRANSPOSED:
        v_offset = head * WIDTH * PAGE + dim[None, :] * PAGE + local_token[:, None]
    else:
        v_offset = row[:, None] * WIDTH + dim[None, :]
    value = tl.load(V + page * V_STRIDE + v_offset, valid[:, None], 0).to(tl.float32)
    ks = tl.load(KS + page * KS_STRIDE + row, valid, -1.0)
    vs = tl.load(VS + page * VS_STRIDE + row, valid, 0.0)
    group = batch * HEADS + head
    tl.store(Key + (group * CAPACITY + token[:, None]) * WIDTH + dim[None, :], key)
    if ROW_MAJOR_VALUE:
        value_block = tl.make_block_ptr(Value + group * CAPACITY * WIDTH, (CAPACITY, WIDTH), (WIDTH, 1),
                                        (begin, 0), (ROWS, WIDTH), (1, 0))
        tl.store(value_block, (value * vs[:, None]).to(tl.float16))
    elif TILED_VALUE:
        tile = group * (CAPACITY // KV_TILE) + begin // KV_TILE
        value_block = tl.make_block_ptr(Value + tile * WIDTH * KV_TILE, (WIDTH, KV_TILE), (KV_TILE, 1),
                                        (0, begin % KV_TILE), (WIDTH, ROWS), (1, 0))
        tl.store(value_block, tl.trans(value * vs[:, None]).to(tl.float16))
    else:
        dst = (group * WIDTH + dim[None, :]) * CAPACITY + token[:, None]
        tl.store(Value + dst, value * vs[:, None])
    tl.store(Scale + group * CAPACITY + token, ks)


def stage_prefill_pages(k, v, table, lengths, keys, block_k, *, tiled_values=False, row_major_values=False):
    """Return dense INT8 K, decoded FP16 V and FP32 K scales, including invalid-key markers."""
    pages, page, heads, width = k.codes.shape
    groups = table.shape[0] * heads
    capacity = triton.cdiv(keys, block_k) * block_k
    device = k.codes.device
    key = torch.empty((groups * capacity, width), device=device, dtype=torch.int8)
    if row_major_values:
        value_shape = (groups * capacity, width)
    elif tiled_values:
        value_shape = ((groups * capacity // block_k) * width, block_k)
    else:
        value_shape = (groups * width, capacity)
    value = torch.empty(value_shape, device=device, dtype=torch.float16)
    scale = torch.empty((groups * capacity,), device=device, dtype=torch.float32)
    options = {"num_warps": 4}
    rows = 16 if device.type == "npu" else 32
    if device.type == "npu":
        options.update(multibuffer=False)
    _stage_prefill_pages[(capacity // rows, heads, table.shape[0])](
        k.codes, v.codes, k.scales, v.scales, table, lengths, key, value, scale,
        keys, capacity, width, heads, pages, page, table.stride(0),
        k.codes.stride(0), v.codes.stride(0), k.scales.stride(0), v.scales.stride(0),
        v.page_transposed, rows, block_k, tiled_values, row_major_values, **options,
    )
    return key, value, scale, capacity



@triton.jit
def _complete_geometry(Table, Lengths, Offsets, Full,
                       KEYS: tl.constexpr, QUERIES: tl.constexpr, PAGES: tl.constexpr,
                       STRIDE: tl.constexpr, LOGICAL_PAGES: tl.constexpr, TILE: tl.constexpr):
    batch = tl.program_id(0)
    lane = tl.arange(0, TILE)
    page = tl.load(Table + batch * STRIDE + lane, lane < LOGICAL_PAGES, -1)
    good_page = (lane >= LOGICAL_PAGES) | ((page >= 0) & (page < PAGES))
    bounds = (tl.load(Lengths + batch) == KEYS) & (tl.load(Offsets + batch) == batch * QUERIES)
    bounds = bounds & (tl.load(Offsets + batch + 1) == (batch + 1) * QUERIES)
    tl.store(Full + batch * 16, (bounds & (tl.min(good_page.to(tl.int32), axis=0) != 0)).to(tl.int32))


def complete_geometry(table, lengths, offsets, keys, queries, page, pages):
    """Check full-length groups and a complete page table inside the captured graph."""
    full = torch.empty((table.shape[0], 16), dtype=torch.int32, device=table.device)
    logical_pages = triton.cdiv(keys, page)
    _complete_geometry[(table.shape[0],)](
        table, lengths, offsets, full, keys, queries, pages, table.stride(0),
        logical_pages, triton.next_power_of_2(logical_pages), num_warps=4,
    )
    return full
