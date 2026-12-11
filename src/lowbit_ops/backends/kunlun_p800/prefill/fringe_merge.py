import triton
import triton.language as tl

@triton.jit
def combine_partial(partial,weight,out,Q:tl.constexpr,W:tl.constexpr,FIRST,
                    SPLITS:tl.constexpr,CHUNK:tl.constexpr):
    h=tl.program_id(1)
    indices=tl.program_id(0)*CHUNK+tl.arange(0,CHUNK)
    row=indices//128
    channel=indices%128
    stat=(h*W+row)*SPLITS
    accum=tl.zeros((CHUNK,),tl.float32)
    for s in range(SPLITS):
        x=tl.load(partial+(stat+s)*128+channel)
        w=tl.load(weight+stat+s)
        accum+=x*w
    tl.store(out+((FIRST+row)*32+h)*128+channel,accum)


@triton.jit
def scan_direct_mass(masses, inverse, flags, W: tl.constexpr, SPLITS: tl.constexpr,
                     LOW: tl.constexpr, HIGH: tl.constexpr):
    head = tl.program_id(0)
    row = tl.arange(0, W)
    total = tl.zeros((W,), tl.float32)
    for split in range(SPLITS):
        total += tl.load(masses + (head * SPLITS + split) * W + row)
    low = tl.full((W,), LOW, tl.float32)
    high = tl.full((W,), HIGH, tl.float32)
    good = (total >= low) & (total <= high)
    tl.store(inverse + head * W + row, 1.0 / tl.maximum(total, low))
    tl.store(flags + head, tl.sum(good.to(tl.int32), 0) != W)


@triton.jit
def merge_direct(partial, inverse, out, W: tl.constexpr, FIRST: tl.constexpr,
                 SPLITS: tl.constexpr, CHUNK: tl.constexpr):
    head = tl.program_id(1)
    index = tl.program_id(0) * CHUNK + tl.arange(0, CHUNK)
    row = index // 128
    channel = index % 128
    stat = (head * W + row) * SPLITS
    accum = tl.zeros((CHUNK,), tl.float32)
    for split in range(SPLITS):
        accum += tl.load(partial + (stat + split) * 128 + channel)
    inv = tl.load(inverse + head * W + row)
    tl.store(out + ((FIRST + row) * 32 + head) * 128 + channel, accum * inv)


@triton.jit
def scan_mixed_mass(history, tail, inverse, flags, W: tl.constexpr, BQ: tl.constexpr,
                    SPLITS: tl.constexpr, HIST: tl.constexpr, LOW: tl.constexpr, HIGH: tl.constexpr,
                    COMPACT_SPLITS: tl.constexpr = False, WINDOW_BATCH: tl.constexpr = False,
                    FIRST_HISTORY_WINDOW: tl.constexpr = 0):
    if WINDOW_BATCH:
        tl.static_assert(COMPACT_SPLITS and HIST == 1 and SPLITS == 2)
        window_slot = tl.program_id(1)
        row_base = window_slot * 32 * W
        history = history + row_base
        tail = tail + row_base
        inverse = inverse + row_base
        flags = flags + window_slot * 32
    head = tl.program_id(0)
    row = tl.arange(0, W)
    tile = row // BQ
    lane = row - tile * BQ
    packed_tile = (head // 2) * (W // BQ) + tile
    packed_row = (head - 2 * (head // 2)) * BQ + lane
    total = tl.zeros((W,), tl.float32)
    history_stride: tl.constexpr = HIST if COMPACT_SPLITS else SPLITS
    tail_stride: tl.constexpr = SPLITS - HIST if COMPACT_SPLITS else SPLITS
    for split in tl.static_range(HIST):
        source = history + (packed_tile * history_stride + split) * (2 * BQ) + packed_row
        if WINDOW_BATCH:
            total += tl.load(source, window_slot >= FIRST_HISTORY_WINDOW, 0.0)
        else:
            total += tl.load(source)
    for split in tl.static_range(HIST, SPLITS):
        tail_split = split - HIST if COMPACT_SPLITS else split
        total += tl.load(tail + (head * tail_stride + tail_split) * W + row)
    good = (total >= LOW) & (total <= HIGH)
    tl.store(inverse + head * W + row, 1.0 / tl.maximum(total, LOW))
    tl.store(flags + head, tl.sum(good.to(tl.int32), 0) != W)


@triton.jit
def merge_mixed_partial(history, tail, inverse, out, W: tl.constexpr, FIRST: tl.constexpr,
                        BQ: tl.constexpr, SPLITS: tl.constexpr, HIST: tl.constexpr,
                        CHUNK: tl.constexpr, KEY_MAJOR: tl.constexpr=False,
                        COMPACT_SPLITS: tl.constexpr = False, WINDOW_BATCH: tl.constexpr = False,
                        FIRST_HISTORY_WINDOW: tl.constexpr = 0):
    if WINDOW_BATCH:
        tl.static_assert(COMPACT_SPLITS and HIST == 1 and SPLITS == 2 and not KEY_MAJOR)
        window_slot = tl.program_id(2)
        row_base = window_slot * 32 * W
        history = history + row_base * 128
        tail = tail + row_base * 128
        inverse = inverse + row_base
        first_query = FIRST + window_slot * W
    else:
        first_query = FIRST
    head = tl.program_id(1)
    block = tl.program_id(0)
    lanes = tl.arange(0, CHUNK)
    row = block * (CHUNK // 128) + lanes // 128
    channel = lanes % 128
    tiles_per_block: tl.constexpr = BQ // (CHUNK // 128)
    tile = block // tiles_per_block
    local_row = (block - tile * tiles_per_block) * (CHUNK // 128) + lanes // 128
    packed_tile = (head // 2) * (W // BQ) + tile
    packed_row = (head - 2 * (head // 2)) * BQ + local_row
    history_stride: tl.constexpr = HIST if COMPACT_SPLITS else SPLITS
    tail_stride: tl.constexpr = SPLITS - HIST if COMPACT_SPLITS else SPLITS
    hist_base = (packed_tile * 2 * BQ + packed_row) * history_stride
    tail_base = (head * W + row) * tail_stride
    total = tl.zeros((CHUNK,), tl.float32)
    for split in tl.static_range(HIST):
        if KEY_MAJOR:
            offset = ((packed_tile * history_stride + split) * 128 + channel) * (2 * BQ) + packed_row
        else:
            offset = (hist_base + split) * 128 + channel
        if WINDOW_BATCH:
            total += tl.load(history + offset, window_slot >= FIRST_HISTORY_WINDOW, 0.0)
        else:
            total += tl.load(history + offset)
    for split in tl.static_range(HIST, SPLITS):
        tail_split = split - HIST if COMPACT_SPLITS else split
        total += tl.load(tail + (tail_base + tail_split) * 128 + channel)
    inv = tl.load(inverse + head * W + row)
    tl.store(out + ((first_query + row) * 32 + head) * 128 + channel,total * inv)
