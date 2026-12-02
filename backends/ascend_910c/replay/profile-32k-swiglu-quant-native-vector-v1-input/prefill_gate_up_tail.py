"""Materialized INT32 diagnostic with a batched SwiGLU-quant TLE tail."""
import torch
import triton
import triton.language as tl


@triton.jit
def _owners(prefix, result, EXPERTS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ends = tl.load(prefix + tl.arange(0, EXPERTS)).to(tl.int32)
    owner = tl.sum((row[:, None] >= ends[None, :]).to(tl.int32), 1)
    tl.store(result + row, owner)


@triton.jit
def _tail(raw, owners, token_scale, channels, codes, output_scale,
          ROWS: tl.constexpr, WIDTH: tl.constexpr, TILE_M: tl.constexpr, TILE_N: tl.constexpr):
    rows = tl.program_id(0) * TILE_M + tl.arange(0, TILE_M)
    cols = tl.arange(0, TILE_N)
    mask = (rows[:, None] < ROWS) & (cols[None, :] < WIDTH)
    owner = tl.load(owners + rows, rows < ROWS, other=0)
    rs = tl.load(token_scale + rows, rows < ROWS, other=0.0)
    raw_offset = rows[:, None] * (2 * WIDTH) + cols[None, :]
    scale_offset = owner[:, None] * (2 * WIDTH) + cols[None, :]
    gate = tl.load(raw + raw_offset, mask, other=0).to(tl.float32) * rs[:, None]
    gate = gate * tl.load(channels + scale_offset, mask, other=0.0)
    up = tl.load(raw + raw_offset + WIDTH, mask, other=0).to(tl.float32) * rs[:, None]
    up = up * tl.load(channels + scale_offset + WIDTH, mask, other=0.0)
    value = (gate / (1.0 + tl.exp(-gate))) * up
    scale = tl.max(tl.abs(value), 1) * (1.0 / 127.0)
    divisor = tl.where(scale > 0.0, scale, 1.0)
    scaled = value / divisor[:, None]
    floor = tl.floor(scaled)
    fraction = scaled - floor
    odd_half = (fraction == 0.5) & ((floor.to(tl.int32) & 1) != 0)
    rounded = floor + ((fraction > 0.5) | odd_half).to(tl.float32)
    clipped = tl.maximum(tl.minimum(rounded, 127.0), -127.0).to(tl.int8)
    tl.store(codes + rows[:, None] * WIDTH + cols[None, :], clipped, mask)
    tl.store(output_scale + rows, scale, rows < ROWS)


def row_owners(prefix, rows):
    num_experts = prefix.numel()
    assert num_experts == 128 and rows % 32 == 0
    result = torch.empty(rows, dtype=torch.int32, device=prefix.device)
    _owners[(rows // 32,)](prefix, result, num_experts, 32, num_warps=4, multibuffer=False)
    return result


def gate_up_tail(raw, owners, token_scale, channels, tile_m):
    rows, doubled = raw.shape
    width = doubled // 2
    assert doubled == 768 and raw.is_contiguous() and raw.dtype == torch.int32
    assert owners.shape == token_scale.shape == (rows,)
    assert channels.shape == (128, doubled) and channels.is_contiguous()
    codes = torch.empty((rows, width), dtype=torch.int8, device=raw.device)
    scales = torch.empty((rows,), dtype=torch.float32, device=raw.device)
    _tail[(triton.cdiv(rows, tile_m),)](raw, owners, token_scale, channels, codes, scales,
                                       rows, width, tile_m, triton.next_power_of_2(width),
                                       num_warps=4, multibuffer=False, enable_fp_fusion=False)
    return codes, scales
