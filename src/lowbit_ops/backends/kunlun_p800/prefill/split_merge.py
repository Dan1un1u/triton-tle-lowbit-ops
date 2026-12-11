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
def merge_direct_and_check(partial, masses, tile_guards, out, Q: tl.constexpr,
                           W: tl.constexpr, FIRST: tl.constexpr, SPLITS: tl.constexpr,
                           ROWS: tl.constexpr, LOW: tl.constexpr, HIGH: tl.constexpr):
    head = tl.program_id(1)
    block = tl.program_id(0)
    start = block * ROWS
    row = start + tl.arange(0, ROWS)
    denom = tl.zeros((ROWS,),tl.float32)
    y = tl.zeros((ROWS,128),tl.float32)
    for s in range(SPLITS):
        denom += tl.load(masses+(head*SPLITS+s)*W+row)
        numerator = tl.make_block_ptr(partial+head*W*SPLITS*128,
                          (W,SPLITS*128),(SPLITS*128,1),(start,s*128),(ROWS,128),(1,0))
        y += tl.load(numerator)
    inverse = 1.0 / tl.maximum(denom,LOW)
    good = (denom>=LOW) & (denom<=HIGH)
    tl.store(tile_guards+head*(W//ROWS)+block,tl.sum(good.to(tl.int32),0)!=ROWS)
    dst = tl.make_block_ptr(out+head*128,(Q,128),(32*128,1),
                            (FIRST+start,0),(ROWS,128),(1,0))
    tl.store(dst,(y*inverse[:,None]).to(tl.bfloat16))
