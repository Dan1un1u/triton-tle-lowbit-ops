"""Keep routing metadata and activation writes in separate Ascend Vector workgroups."""
import torch
import triton
import triton.language as tl

from decode_projection import WIDTH, _symmetric_codes
from prior_route import EXPERTS, SLOTS


@triton.jit
def _write_metadata(topk, order_out, prefix_out, sorted_out=None, INDEXED: tl.constexpr=False):
    slot = tl.arange(0, 8)
    ids = tl.load(topk + slot).to(tl.int32)
    order = tl.sum((ids[:, None] > ids[None, :]).to(tl.int32), axis=1)
    tl.store(order_out + slot, order)
    if INDEXED:
        expert_ids = tl.sum(tl.where(order[:, None] == slot[None, :], ids[:, None], 0), axis=0)
        tl.store(sorted_out + slot, expert_ids)
    bins = tl.arange(0, 128)
    prefix = tl.full((128,), 0, tl.int32)
    for j in tl.static_range(8):
        expert = tl.load(topk + j).to(tl.int32)
        prefix += (bins >= expert).to(tl.int32)
    tl.store(prefix_out + bins, prefix.to(tl.int64))


@triton.jit
def _write_activations(x, code_out, scale_out, block_id, D: tl.constexpr, ROWS: tl.constexpr):
    lane = tl.arange(0, D)
    code, scale = _symmetric_codes(tl.load(x + lane).to(tl.float32))
    first = block_id * ROWS
    for row in tl.static_range(ROWS):
        index = first + row
        tl.store(code_out + index * D + lane, code)
        tl.store(scale_out + index, scale)


@triton.jit
def _route_metadata(topk, order, prefix):
    _write_metadata(topk, order, prefix)


@triton.jit
def _route_activations(x, codes, scales, D: tl.constexpr, ROWS: tl.constexpr):
    _write_activations(x, codes, scales, tl.program_id(0), D, ROWS)


@triton.jit
def _route_parallel(x, topk, codes, order, prefix, scales, D: tl.constexpr, ROWS: tl.constexpr):
    group = tl.program_id(0)
    if group == 0:
        _write_metadata(topk, order, prefix)
    else:
        _write_activations(x, codes, scales, group - 1, D, ROWS)


def split_route(x, topk, rows=4, separate_launch=False):
    activations = torch.empty((SLOTS, WIDTH), device=x.device, dtype=torch.int8)
    order = torch.empty((SLOTS,), device=x.device, dtype=torch.int32)
    prefix = torch.empty((EXPERTS,), device=x.device, dtype=torch.int64)
    scale = torch.empty((SLOTS,), device=x.device, dtype=torch.float32)
    options = dict(num_warps=4, multibuffer=False, enable_fp_fusion=False)
    if separate_launch:
        _route_metadata[(1,)](topk, order, prefix, **options)
        _route_activations[(SLOTS // rows,)](x, activations, scale, WIDTH, rows, **options)
    else:
        _route_parallel[(SLOTS // rows + 1,)](x, topk, activations, order, prefix, scale,
                                             WIDTH, rows, **options)
    return activations, order, prefix, scale


@triton.jit
def _route_parallel_indexed(x, topk, codes, order, prefix, scales, sorted_out,
                            D: tl.constexpr, ROWS: tl.constexpr):
    group = tl.program_id(0)
    if group == 0:
        _write_metadata(topk, order, prefix, sorted_out, True)
    else:
        _write_activations(x, codes, scales, group - 1, D, ROWS)


def split_route_indexed(x, topk):
    activations = torch.empty((SLOTS, WIDTH), device=x.device, dtype=torch.int8)
    order = torch.empty((SLOTS,), device=x.device, dtype=torch.int32)
    prefix = torch.empty((EXPERTS,), device=x.device, dtype=torch.int64)
    scale = torch.empty((SLOTS,), device=x.device, dtype=torch.float32)
    sorted_out = torch.empty((SLOTS,), device=x.device, dtype=torch.int32)
    _route_parallel_indexed[(3,)](x, topk, activations, order, prefix, scale, sorted_out, WIDTH, 4,
                                   num_warps=4, multibuffer=False, enable_fp_fusion=False)
    return (activations, order, prefix, scale), sorted_out
