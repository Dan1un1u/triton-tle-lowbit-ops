"""One-token top-8 dispatch for the existing W8A8 expert contract."""
import torch
import triton
import triton.language as tl

from decode_projection import WIDTH, _symmetric_codes


EXPERTS, SLOTS = 128, 8


@triton.jit
def _decode_route(x, topk, activations, rows_out, prefix_out, scale_out,
                  D: tl.constexpr, ROWS: tl.constexpr):
    lane = tl.arange(0, D)
    values = tl.load(x + lane).to(tl.float32)
    codes, scale = _symmetric_codes(values)
    group = tl.program_id(0)
    rows = group * ROWS + tl.arange(0, ROWS)
    tl.store(activations + rows[:, None] * D + lane[None, :], codes[None, :])
    tl.store(scale_out + rows, scale)
    if group == 0:
        slots = tl.arange(0, 8)
        experts = tl.load(topk + slots).to(tl.int32)
        order = tl.sum((experts[:, None] > experts[None, :]).to(tl.int32), axis=1)
        tl.store(rows_out + slots, order)
        bins = tl.arange(0, 128)
        prefix = tl.sum((bins[:, None] >= experts[None, :]).to(tl.int32), axis=1)
        tl.store(prefix_out + bins, prefix.to(tl.int64))


def fast_route(x, topk, rows_per_block=8):
    activations = torch.empty((SLOTS, WIDTH), device=x.device, dtype=torch.int8)
    indices = torch.empty((SLOTS,), device=x.device, dtype=torch.int32)
    prefix = torch.empty((EXPERTS,), device=x.device, dtype=torch.int64)
    scales = torch.empty((SLOTS,), device=x.device, dtype=torch.float32)
    _decode_route[(SLOTS // rows_per_block,)](x, topk, activations, indices, prefix, scales,
                                            WIDTH, rows_per_block, num_warps=4, multibuffer=False,
                                            enable_fp_fusion=False)
    return activations, indices, prefix, scales


def stock_route(x, topk):
    codes, rows, prefix, scales = torch.ops._C_ascend.npu_moe_init_routing_custom(
        x, topk, active_num=SLOTS, expert_num=EXPERTS, expert_tokens_num_type=0,
        expert_tokens_num_flag=True, active_expert_range=[0, EXPERTS], quant_mode=1,
    )
    return codes, rows, prefix.to(torch.int64), scales
