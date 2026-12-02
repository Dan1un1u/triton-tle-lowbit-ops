"""Single-token W8A8 gate/up projection and exact-scale SwiGLU quantization."""
import torch
import torch_npu
import triton
import triton.language as tl
from triton.experimental.tle import language as tle


EXPERTS, ROWS, INPUT, WIDTH = 128, 8, 2048, 384
GATE_UP = WIDTH * 2


@triton.jit
def compact_groups(prefix, groups):
    rows = tl.arange(0, 8)
    experts = tl.arange(0, 128)
    end = tl.load(prefix + experts).to(tl.int32)
    selected = tl.sum((end[None, :] <= rows[:, None]).to(tl.int32), 1)
    tl.store(groups + rows * 2, selected.to(tl.int64))
    tl.store(groups + rows * 2 + 1, 1)


def active_rows(prefix):
    groups = torch.empty((ROWS, 2), dtype=torch.int64, device=prefix.device)
    compact_groups[(1,)](prefix, groups, num_warps=4, multibuffer=False)
    return groups


@triton.jit
def _gate_tiles(x, w_nz, r, expert, n, step, K: tl.constexpr, N: tl.constexpr,
                TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    a_row = tl.arange(0, 16)
    k = step * TILE_K + tl.arange(0, TILE_K)
    a_ptr = x + r * K + tl.broadcast_to(k[None, :], (16, TILE_K))
    a = tle.load(a_ptr, mask=(a_row[:, None] == 0), other=0, is_async=True)
    off = (((expert * (N // 32) + n[None, :] // 32) * (K // 16) + k[:, None] // 16) * 16
           + k[:, None] % 16) * 32 + n[None, :] % 32
    b = tle.load(w_nz + off, is_async=True)
    return a, b


@triton.jit
def raw_gate_up(x, w_nz, prefix, out,
                K: tl.constexpr, N: tl.constexpr, TILE_N: tl.constexpr, TILE_K: tl.constexpr):
    r = tl.program_id(0)
    n = tl.program_id(1) * TILE_N + tl.arange(0, TILE_N)
    end = tl.load(prefix + tl.arange(0, 128)).to(tl.int32)
    expert = tl.sum((end <= r).to(tl.int32), 0)
    a, b = _gate_tiles(x, w_nz, r, expert, n, 0, K, N, TILE_N, TILE_K)
    acc = tl.dot(a, b, out_dtype=tl.int32)
    for step in range(1, K // TILE_K):
        a, b = _gate_tiles(x, w_nz, r, expert, n, step, K, N, TILE_N, TILE_K)
        acc = tl.dot(a, b, acc, out_dtype=tl.int32)
    out_ptr = out + r * N + tl.broadcast_to(n[None, :], (16, TILE_N))
    tl.store(out_ptr, acc, mask=tl.arange(0, 16)[:, None] == 0)


def triton_dot(x, w, prefix, tile_n, tile_k):
    output = torch.empty((ROWS, GATE_UP), dtype=torch.int32, device=x.device)
    raw_gate_up[(ROWS, triton.cdiv(GATE_UP, tile_n), 1)](
        x, w, prefix, output, INPUT, GATE_UP, tile_n, tile_k, num_warps=4,
        multibuffer=False, enable_fp_fusion=False,
    )
    return output


@triton.jit
def gate_up_epilogue(raw, prefix, row_scale, channel_scale, out, out_scale, WIDTH: tl.constexpr,
                     BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    end = tl.load(prefix + tl.arange(0, 128)).to(tl.int32)
    expert = tl.sum((end <= row).to(tl.int32), 0)
    scale = tl.load(row_scale + row)
    x1 = tl.load(raw + row * (2 * WIDTH) + lane, lane < WIDTH, other=0).to(tl.float32)
    x2 = tl.load(raw + row * (2 * WIDTH) + WIDTH + lane, lane < WIDTH, other=0).to(tl.float32)
    s1 = tl.load(channel_scale + expert * (2 * WIDTH) + lane, lane < WIDTH, other=0)
    s2 = tl.load(channel_scale + expert * (2 * WIDTH) + WIDTH + lane, lane < WIDTH, other=0)
    gate, up = x1 * scale * s1, x2 * scale * s2
    result = (gate / (1.0 + tl.exp(-gate))) * up
    maximum = tl.max(tl.abs(result), 0)
    quant_scale = maximum * (1.0 / 127.0)
    divisor = tl.where(quant_scale == 0, 1.0, quant_scale)
    q = result / divisor
    lower = tl.floor(q)
    fraction = q - lower
    increment = (fraction > 0.5) | ((fraction == 0.5) & ((lower.to(tl.int32) & 1) != 0))
    code = tl.maximum(tl.minimum(lower + increment.to(tl.float32), 127.0), -127.0)
    tl.store(out + row * WIDTH + lane, code.to(tl.int8), lane < WIDTH)
    tl.store(out_scale + row, quant_scale)


def epilogue(raw, prefix, row_scale, channel_scale):
    code = torch.empty((ROWS, WIDTH), device=raw.device, dtype=torch.int8)
    scale = torch.empty((ROWS,), device=raw.device, dtype=torch.float32)
    gate_up_epilogue[(ROWS,)](raw, prefix, row_scale, channel_scale, code, scale,
                             WIDTH, triton.next_power_of_2(WIDTH), num_warps=4, multibuffer=False,
                             enable_fp_fusion=False)
    return code, scale


def cann_dot(x, w, groups, group_list_type):
    result, = torch_npu.npu_grouped_matmul(x=[x], weight=[w], group_list=groups, group_type=0,
                                           group_list_type=group_list_type, split_item=2,
                                           output_dtype=torch.int32)
    return result
