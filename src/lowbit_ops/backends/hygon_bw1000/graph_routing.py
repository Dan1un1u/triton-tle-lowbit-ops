"""Fused route gathering and weighted reduction for BW1000 Prefill."""

import torch
import triton
import triton.language as tl

from lowbit_ops.ops.gemm.kernels import expert_row_tiles

from lowbit_ops.backends.hygon_bw1000 import graph_decode as graph_decode
from lowbit_ops.backends.hygon_bw1000.prefill_moe import fused_gate_swiglu, indexed_down


pipeline = graph_decode.pipeline
shared = pipeline.shared
_original_moe = shared._moe


@triton.jit
def _gather_routes(Codes, Scales, Order, Gathered, RowScales, Inverse, WIDTH: tl.constexpr):
    sorted_row = tl.program_id(0) * 2 + tl.arange(0, 2)
    col = tl.arange(0, WIDTH)
    route = tl.load(Order + sorted_row).to(tl.int32)
    token = route // 8
    code = tl.load(Codes + token[:, None] * WIDTH + col[None, :])
    scale = tl.load(Scales + token)
    tl.store(Gathered + sorted_row[:, None] * WIDTH + col[None, :], code)
    tl.store(RowScales + sorted_row, scale)
    tl.store(Inverse + route, sorted_row)


@triton.jit
def _invert_routes(Order, Inverse, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    route = tl.load(Order + row, row < COUNT, other=0)
    tl.store(Inverse + route, row, row < COUNT)


@triton.jit
def _combine_routes(Down, Weights, Inverse, Out, WIDTH: tl.constexpr, FACTOR: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * 1024 + tl.arange(0, 1024)
    route = token * 8 + tl.arange(0, 8)
    row = route if Inverse is None else tl.load(Inverse + route)
    values = tl.load(Down + row[:, None] * WIDTH + col[None, :]).to(tl.float32)
    weights = tl.load(Weights + route).to(tl.float32)
    result = tl.sum(values * weights[:, None], axis=0)
    tl.store(Out + token * WIDTH + col, result * FACTOR)


def _prefill_moe(self, layer, x, topk_weights, topk_ids, shared_experts_input=None, use_nn_moe=False,
                 i_q=None, i_s=None, shared_output=None, routed_scaling_factor=None):
    if (not pipeline._prefill_feature("routing") or topk_ids.shape != (8192, 8)
            or x.shape != (8192, 2048) or not topk_weights.is_contiguous()
            or (routed_scaling_factor is not None and not isinstance(routed_scaling_factor, (int, float)))):
        return _original_moe(self, layer, x, topk_weights, topk_ids, shared_experts_input, use_nn_moe,
                             i_q, i_s, shared_output, routed_scaling_factor)
    if layer.expert_map is not None or layer.apply_router_weight_on_input or shared_output is not None:
        raise RuntimeError("The BW1000 route fusion uses local experts and post-Down route weights")

    codes, scales = shared._take_codes(x)
    tokens, width = codes.shape
    ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
    order = ids.argsort()
    sorted_ids = ids.index_select(0, order)
    boundaries = torch.arange(layer.global_num_experts + 1, dtype=ids.dtype, device=ids.device)
    offsets = torch.searchsorted(sorted_ids, boundaries, out_int32=True)
    block_shape = shared._EXPERT_TILE
    counts = offsets.diff().contiguous()

    routes = order.numel()
    inverse = torch.empty(routes, device=ids.device, dtype=torch.int32)
    fused = pipeline._prefill_feature("expert_fusion")
    read_tokens = fused and pipeline._prefill_feature("expert_read_token")
    if read_tokens:
        _invert_routes[(triton.cdiv(routes, 512),)](order, inverse, routes, 512, num_warps=4)
        packed, row_scales = codes, scales
        pipeline._record_feature("expert_read_token")
    else:
        packed = torch.empty((routes, width), device=codes.device, dtype=codes.dtype)
        row_scales = torch.empty(routes, device=scales.device, dtype=scales.dtype)
        _gather_routes[(routes // 2,)](
            codes, scales, order, packed, row_scales, inverse, width,
            num_warps=2, num_stages=1, enable_fp_fusion=False,
        )
    if fused:
        mid, mid_scales = fused_gate_swiglu(
            packed, layer.w13_weight, row_scales, layer.w13_weight_scale, counts,
            tile_m=64, tile_n=128, tile_k=64, warps=4, stages=1,
            route_order=order if read_tokens else None,
        )
        down = indexed_down(
            mid, layer.w2_weight, mid_scales, layer.w2_weight_scale, counts,
            tile_m=128, tile_n=128, tile_k=128, warps=8, stages=2,
        )
        pipeline._record_feature("expert_fusion")
    else:
        tiles = expert_row_tiles(counts, block_m=block_shape[0])
        gate_up = shared.grouped_int8_gemm(
            packed, layer.w13_weight, row_scales, layer.w13_weight_scale, tiles,
            output_dtype=x.dtype, block_shape=block_shape, num_stages=1,
        )
        mid, mid_scales = shared.swiglu_int8(gate_up)
        down = shared.grouped_int8_gemm(
            mid, layer.w2_weight, mid_scales, layer.w2_weight_scale, tiles,
            output_dtype=x.dtype, block_shape=block_shape, num_stages=1,
        )
    result = torch.empty_like(x)
    factor = 1.0 if routed_scaling_factor is None else routed_scaling_factor
    _combine_routes[(tokens, width // 1024)](
        down, topk_weights, inverse, result, width, factor,
        num_warps=4, num_stages=1, enable_fp_fusion=False,
    )
    for name in ("gate_up", "swiglu", "down"):
        shared._count(name, tokens)
    pipeline._record_feature("routing")
    return result


class Worker(graph_decode.Worker):
    def load_model(self, *args, **kwargs):
        shared._moe = _prefill_moe
        pipeline._FEATURE_COUNTS.update(routing=192, expert_fusion=192, expert_read_token=192)
        return super().load_model(*args, **kwargs)


class Audit(graph_decode.Audit):
    pass
