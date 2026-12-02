"""W8A8 single-token down projection modes for the 910C."""
import torch
import torch_npu
import triton
import triton.language as tl


EXPERTS, SLOTS, K, N = 128, 8, 384, 2048
TILE = 128


@triton.jit
def _sorted_rows(prefix, order):
    slot = tl.arange(0, 8)
    source_row = tl.abs(tl.load(order + slot).to(tl.int32))
    boundaries = tl.load(prefix + tl.arange(0, 128)).to(tl.int32)
    expert = tl.sum((boundaries[None, :] <= source_row[:, None]).to(tl.int32), 1)
    return source_row, expert


@triton.jit
def _down_tail(raw, prefix, order, row_scale, channels, probs, output, N: tl.constexpr, BLOCK: tl.constexpr,
               RAW: tl.constexpr, DIRECT_IDS: tl.constexpr):
    column = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.arange(0, 8)
    weight = tl.load(probs + slot).to(tl.float32)
    if RAW:
        if DIRECT_IDS:
            source_row = tl.abs(tl.load(order + slot).to(tl.int32))
            expert = tl.load(prefix + slot).to(tl.int32)
        else:
            source_row, expert = _sorted_rows(prefix, order)
        activation_scale = tl.load(row_scale + source_row)
        channel_scale = tl.load(channels + expert[:, None] * N + column[None, :]).to(tl.float32)
        accum = tl.load(raw + source_row[:, None] * N + column[None, :]).to(tl.float32)
        projected = (accum * activation_scale[:, None] * channel_scale).to(tl.bfloat16).to(tl.float32)
    else:
        source_row = tl.abs(tl.load(order + slot).to(tl.int32))
        projected = tl.load(raw + source_row[:, None] * N + column[None, :]).to(tl.float32)
    merged = tl.sum(projected * weight[:, None], axis=0)
    tl.store(output + column, merged.to(tl.bfloat16))


@triton.jit
def _down_vector_nz(codes, w, prefix, order, row_scale, channels, probs, output,
                    K: tl.constexpr, N: tl.constexpr, BLOCK_K: tl.constexpr, SHORT: tl.constexpr):
    # NZ stores each contiguous block as [N//32, K//16, 16, 32].
    tile = tl.program_id(0)
    inner = tl.arange(0, 32)
    slot = tl.arange(0, 8)
    source_row, expert = _sorted_rows(prefix, order)
    col = tile * 32 + inner
    accum = tl.full((8, 32), 0, tl.int32)
    local_k = tl.arange(0, BLOCK_K)
    for step in range(K // BLOCK_K):
        k = step * BLOCK_K + local_k
        a = tl.load(codes + source_row[:, None] * K + k[None, :])
        base = (expert * (N // 32) + tile) * K * 32
        b = tl.load(w + base[:, None, None] + k[None, :, None] * 32 + inner[None, None, :])
        if SHORT:
            prod = a[:, :, None].to(tl.int16) * b.to(tl.int16)
        else:
            prod = a[:, :, None].to(tl.int32) * b.to(tl.int32)
        accum += tl.sum(prod.to(tl.int32), axis=1)
    a_scale = tl.load(row_scale + source_row)
    w_scale = tl.load(channels + expert[:, None] * N + col[None, :]).to(tl.float32)
    dot = (accum.to(tl.float32) * a_scale[:, None] * w_scale).to(tl.bfloat16).to(tl.float32)
    probability = tl.load(probs + slot).to(tl.float32)
    out = tl.sum(dot * probability[:, None], axis=0)
    tl.store(output + col, out.to(tl.bfloat16))


def project(codes, weight, prefix, row_scale, channels, *, raw=False):
    params = {} if raw else {"scale": [channels], "per_token_scale": [row_scale]}
    output, = torch_npu.npu_grouped_matmul(
        x=[codes], weight=[weight], group_list=prefix, split_item=2, group_type=0,
        group_list_type=0, output_dtype=torch.int32 if raw else torch.bfloat16, **params,
    )
    return output


def tail(values, prefix, order, row_scale, channels, probs, *, raw, expert_ids=None, tile=TILE):
    output = torch.empty((1, N), dtype=torch.bfloat16, device=values.device)
    group_input = prefix if expert_ids is None else expert_ids
    _down_tail[(N // tile,)](
        values, group_input, order, row_scale, channels, probs, output, N, tile, raw, expert_ids is not None,
        num_warps=4, multibuffer=False, enable_fp_fusion=False,
    )
    return output


def vector_nz(codes, weight, prefix, order, row_scale, channels, probs, bk, short):
    output = torch.empty((1, N), dtype=torch.bfloat16, device=codes.device)
    _down_vector_nz[(N // 32,)](
        codes, weight, prefix, order, row_scale, channels, probs, output, K, N, bk, short,
        num_warps=4, multibuffer=False, enable_fp_fusion=False,
    )
    return output
