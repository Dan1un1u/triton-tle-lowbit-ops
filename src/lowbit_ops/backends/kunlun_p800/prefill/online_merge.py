import triton
import triton.language as tl


@triton.jit
def merge_weights(history_mass, history_peak, history_upper, tail_mass, tail_peak, weights, flags, inverse_rows,
                  W:tl.constexpr,BQ:tl.constexpr,FIRST_HISTORY_WINDOW:tl.constexpr,SAMPLED:tl.constexpr=False,REORDER:tl.constexpr=False):
    head = tl.program_id(0)
    window = tl.program_id(1)
    row = tl.arange(0, W)
    base = window * 32 * W
    packed_tile = (head // 2) * (W // BQ) + row // BQ
    packed_row = (head % 2) * BQ + row % BQ
    history_row = base + packed_tile * (2 * BQ) + packed_row
    tail_row = base + head * W + row
    use_history = window >= FIRST_HISTORY_WINDOW
    if REORDER:
        history_row = tl.load(inverse_rows + history_row)
    hmax = tl.load(history_peak + history_row, use_history, -float("inf"))
    hmass = tl.load(history_mass + history_row, use_history, 0.0)
    tmax = tl.load(tail_peak + tail_row)
    tmass = tl.load(tail_mass + tail_row)
    center = tl.maximum(hmax, tmax)
    hweight = tl.where(use_history, tl.exp(hmax - center), 0.0)
    tweight = tl.exp(tmax - center)
    total = hmass * hweight + tmass * tweight
    if SAMPLED:
        upper = tl.load(history_upper + history_row, use_history, 0.0)
        low_mass = ~(hmass >= .05)
        half_range = ~((upper >= 0.) & (upper <= 64000.))
        invalid_merge = ~((tmass >= 0.) & (tmass <= 4.03428793e21) &
                          (total > 0.0) & (total <= 4.03428793e21))
        good = ~(low_mass | half_range | invalid_merge)
        reason = ((tl.sum(low_mass.to(tl.int32), 0) > 0).to(tl.int32) |
                  ((tl.sum(half_range.to(tl.int32), 0) > 0).to(tl.int32) << 1) |
                  ((tl.sum(invalid_merge.to(tl.int32), 0) > 0).to(tl.int32) << 2))
    else:
        good = (total > 0.0) & (total <= 32768.0 * 1.01)
        reason = tl.sum(good.to(tl.int32), 0) != W
    divisor = tl.where(good,total,1.0)
    tl.store(weights + 2 * tail_row,hweight/divisor)
    tl.store(weights + 2 * tail_row+1,tweight/divisor)
    tl.store(flags + window * 32 + head,reason)


@triton.jit
def merge_values(history,tail,weights,output,inverse_rows,W:tl.constexpr,BQ:tl.constexpr,
                 CHUNK:tl.constexpr,FIRST_HISTORY_WINDOW:tl.constexpr,REORDER:tl.constexpr=False):
    head=tl.program_id(1)
    window=tl.program_id(2)
    offset=tl.program_id(0)*CHUNK+tl.arange(0,CHUNK)
    row=offset//128
    channel=offset%128
    base=window*32*W
    packed_tile=(head//2)*(W//BQ)+row//BQ
    packed_row=(head%2)*BQ+row%BQ
    history_row=base+packed_tile*2*BQ+packed_row
    if REORDER:
        history_row = tl.load(inverse_rows + history_row)
    tail_row=base+head*W+row
    h=tl.load(history+history_row*128+channel,window>=FIRST_HISTORY_WINDOW,0)
    t=tl.load(tail+tail_row*128+channel)
    wh=tl.load(weights+2*tail_row)
    wt=tl.load(weights+2*tail_row+1)
    tl.store(output+((window*W+row)*32+head)*128+channel,h*wh+t*wt)

