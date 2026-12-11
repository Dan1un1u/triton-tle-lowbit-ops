"""Keep one padded expert layout through the P800 W8A8 MoE projections."""

from functools import cache
import os

import torch
import triton
import triton.language as tl

from portable.moe_routes import combine_routes
from portable.swiglu import swiglu_int8
from qwen3_int8.kunlun_gemm import _rectangular_gemm

from .raw_prefill import raw_prefill_available, try_swiglu_int8


PREFILL_NATIVE_ROUTE_CALLS = 0
PREFILL_TUNED_EXPERT_GEMM_CALLS = [0, 0]
PREFILL_MIXED_EXPERT_M_CALLS = 0
PREFILL_MIXED_EXPERT_M_TAILS = 0
PREFILL_SORTED_ROUTE_MODE = "stock"
PREFILL_SORTED_ROUTE_CALLS = 0
PREFILL_BOUNDED_ROUTE_MODE = 'stock'
PREFILL_BOUNDED_ROUTE_CALLS = 0
PREFILL_BOUNDED_ROUTE_CHECKS = 0


def use_sorted_route_extents():
    return PREFILL_SORTED_ROUTE_MODE != "stock"


@cache
def _route_plan_kernel():
    from triton.experimental import tle

    from . import raw_prefill_payloads

    @triton.jit
    def prepare_routes(ends, tile_ends, tokens, padded_tokens, experts, restore,
                       TILES: tl.constexpr, ROUTES: tl.constexpr, TASK: tl.constexpr):
        tle.raw.call(raw_prefill_payloads.prepare_moe_routes, (
            ends, tile_ends, tokens, padded_tokens, experts, restore, tl.program_id(0),
            tl.full((), TILES, tl.int32), tl.full((), ROUTES, tl.int32),
            tl.full((), TASK, tl.int32),
        ))

    return prepare_routes


def _native_padded_routes(activation, scales, ends, tile_ends, routed_tokens, tiles):
    global PREFILL_NATIVE_ROUTE_CALLS

    device = activation.device
    block_m = 128
    task = 32
    tokens = torch.empty(tiles * block_m, dtype=torch.int64, device=device)
    experts = torch.empty(tiles, dtype=torch.int32, device=device)
    restore = torch.empty(routed_tokens.numel(), dtype=torch.int32, device=device)
    _route_plan_kernel()[(triton.cdiv(tiles, task),)](
        ends, tile_ends, routed_tokens, tokens, experts, restore, tiles, routed_tokens.numel(), task,
    )
    PREFILL_NATIVE_ROUTE_CALLS += 1
    return activation.index_select(0, tokens), scales.reshape(-1).index_select(0, tokens), experts, restore


def _padded_routes(activation, activation_scale, ends, tile_ends, routed_tokens, block_m):
    """Prepare one set of device-side route indices for both GEMMs."""
    rows = routed_tokens.numel()
    # Captured graphs need a fixed extent. In Prefill, use the actual expert tiles.
    tiles = triton.cdiv(rows, block_m) + ends.numel() - 1
    if rows and not torch.cuda.is_current_stream_capturing():
        tiles = int(tile_ends[-1])
        if (os.environ.get("FLAGOS_P800_PREFILL_NATIVE_ROUTE_PLAN") == "1"
                and block_m == 128 and rows == 8192 * 8 and activation.shape == (8192, 2048)
                and activation.device.type == "cuda" and activation.dtype == torch.int8
                and activation_scale.numel() == 8192 and activation_scale.dtype == torch.float32
                and ends.shape == tile_ends.shape == (128,)
                and ends.dtype == tile_ends.dtype == torch.int32 and routed_tokens.dtype == torch.int64
                and all(t.device == activation.device and t.is_contiguous() and t.data_ptr() % 64 == 0
                        for t in (activation, activation_scale, ends, tile_ends, routed_tokens))
                and raw_prefill_available()):
            return _native_padded_routes(activation, activation_scale, ends, tile_ends, routed_tokens, tiles)
    tiles_per_activation_block = 128 // block_m
    tiles = triton.cdiv(tiles, tiles_per_activation_block) * tiles_per_activation_block
    tile_ids = torch.arange(tiles, dtype=torch.int32, device=activation.device)
    row_ids = torch.arange(rows, dtype=torch.int32, device=activation.device)
    experts = torch.searchsorted(tile_ends, tile_ids, right=True, out_int32=True).clamp_max(ends.numel() - 1)
    row_experts = torch.searchsorted(ends, row_ids, right=True, out_int32=True)
    row_starts = torch.nn.functional.pad(ends[:-1], (1, 0))
    tile_starts = torch.nn.functional.pad(tile_ends[:-1], (1, 0))
    starts = row_starts.index_select(0, experts)
    first = tile_starts.index_select(0, experts)
    lane = torch.arange(block_m, dtype=torch.int32, device=activation.device)
    source = (starts[:, None] + (tile_ids - first)[:, None] * block_m + lane).reshape(-1)
    source = source.clamp(0, rows - 1)
    restore = tile_starts.index_select(0, row_experts) * block_m + row_ids
    restore -= row_starts.index_select(0, row_experts)
    source = routed_tokens.index_select(0, source)
    padded = activation.index_select(0, source)
    scales = activation_scale.reshape(-1).index_select(0, source)
    return padded, scales, experts, restore


def _launch_padded(activation, weight, a_scale, w_scale, experts, output_dtype, block_m, *,
                   tail_experts=None):
    cols, depth = weight.shape[1:]
    block_n, block_k = 256, 256
    full_rows = experts.numel() * block_m
    tail_rows = 0 if tail_experts is None else tail_experts.numel() * 64
    result = torch.empty((activation.shape[0], cols), dtype=output_dtype, device=activation.device)
    if (block_m == 128 and os.environ.get("FLAGOS_P800_PREFILL_TUNED_EXPERT_GEMM") == "1"
            and (cols, depth) in ((1536, 2048), (2048, 768))
            and activation.dtype == weight.dtype == torch.int8
            and activation.is_contiguous() and weight.is_contiguous()
            and a_scale.is_contiguous() and w_scale.is_contiguous()
            and weight.shape[0] == 128 and activation.shape[0] == full_rows + tail_rows):
        from .moe_prefill_gemm import expert_prefill_gemm

        down = depth == 768
        tile_n = 512 if down else 256
        launch_options = dict(num_stages=1 if down else 2, isCloseMemoryAsync=down)
        if experts.numel():
            expert_prefill_gemm[(experts.numel(), cols // tile_n)](
                activation, weight, a_scale, w_scale, result, experts, cols, depth, *weight.stride(), tile_n,
                **launch_options,
            )
        if tail_rows:
            from .expert_mixed_m_gemm import expert_tail_gemm

            expert_tail_gemm[(tail_experts.numel(), cols // tile_n)](
                activation[full_rows:], weight, a_scale[full_rows:], w_scale, result[full_rows:],
                tail_experts, cols, depth, *weight.stride(), tile_n, **launch_options,
            )
        PREFILL_TUNED_EXPERT_GEMM_CALLS[int(down)] += 1
        return result
    assert not tail_rows, "The mixed expert layout requires tuned expert GEMM"
    pipeline = {"num_stages": 2, "isCloseMemoryAsync": False} if block_m == 128 else {}
    _rectangular_gemm[(experts.numel(), cols // block_n)](
        activation, weight, a_scale, w_scale, result, experts, cols, depth, *weight.stride(),
        block_m, block_n, block_k, True, DIRECT_ACCUMULATE=True, NATIVE_INT8=True,
        **pipeline,
    )
    return result


def grouped_moe_padded(activation, scale, gate_w, gate_scale, down_w, down_scale,
                       offsets, output_dtype, *, routed_tokens, order, block_m=32, combine_weights=None):
    """Keep one expert layout and return routed rows or their weighted token sum."""
    padded, steps, experts, restore = _padded_routes(activation, scale, *offsets, routed_tokens, block_m)
    return _run_padded_experts(padded, steps, gate_w, gate_scale, down_w, down_scale,
                               experts, restore, order, output_dtype, block_m, combine_weights)


def _run_padded_experts(padded, steps, gate_w, gate_scale, down_w, down_scale, experts,
                        restore, order, output_dtype, block_m, combine_weights, *, tail_experts=None,
                        expert_prefix=None, device_sizes=None):
    from . import paired_gate_runtime, resident_gate_runtime

    encoded = paired_gate_runtime.try_pair(padded,gate_w,steps,gate_scale,expert_prefix,
                                           tail_experts,output_dtype,device_sizes=device_sizes)
    if device_sizes is not None:
        assert encoded is not None, "Device extents require native Gate/Up and SwiGLU"
    if encoded is None:
        gate=resident_gate_runtime.try_gate(padded,gate_w,steps,gate_scale,expert_prefix,
                                            tail_experts,output_dtype)
        if gate is None:
            gate = _launch_padded(padded, gate_w, steps, gate_scale, experts, output_dtype, block_m,
                                  tail_experts=tail_experts)
        elif resident_gate_runtime.needs_comparison():
            reference = _launch_padded(padded, gate_w, steps, gate_scale, experts, output_dtype, block_m,
                                      tail_experts=tail_experts)
            resident_gate_runtime.compare(reference,gate)
        encoded = try_swiglu_int8(gate, allow_sdnn_half_tile=tail_experts is not None)
        encoded = swiglu_int8(gate) if encoded is None else encoded
    codes, factors = encoded
    from .down_sram_runtime import stats as sram_stats, try_down, warmup_diagnostic
    diagnostic = warmup_diagnostic() and tail_experts is not None
    padded_down = try_down(codes, factors, down_w, down_scale, experts, tail_experts,
                           expert_prefix, device_extents=device_sizes is not None)
    if device_sizes is not None:
        assert padded_down is not None, "Device extents require native Down"
    if padded_down is None:
        padded_down = _launch_padded(codes, down_w, factors, down_scale, experts, output_dtype, block_m,
                                     tail_experts=tail_experts)
    route_order = torch.empty_like(restore).scatter_(0, order, restore)
    if diagnostic:
        stream = torch.cuda.current_stream(padded_down.device)
        print("P800_DOWN_REORDER_QUEUED",sram_stats()["calls"],flush=True)
        stream.synchronize()
        print("P800_DOWN_REORDER_READY",sram_stats()["calls"],flush=True)
    if combine_weights is not None:
        combined = combine_routes(padded_down, combine_weights, route_order.to(torch.int32))
    else:
        combined = padded_down.index_select(0, route_order)
    if diagnostic:
        print("P800_DOWN_COMBINE_QUEUED",sram_stats()["calls"],flush=True)
        stream.synchronize()
        print("P800_DOWN_COMBINE_READY",sram_stats()["calls"],flush=True)
    return combined


def try_grouped_moe_mixed(activation, scale, gate_w, gate_scale, down_w, down_scale,
                          counts, output_dtype, *, order, block_m, combine_weights, sorted_ids=None):
    global PREFILL_NATIVE_ROUTE_CALLS, PREFILL_MIXED_EXPERT_M_CALLS, PREFILL_MIXED_EXPERT_M_TAILS
    global PREFILL_SORTED_ROUTE_CALLS, PREFILL_BOUNDED_ROUTE_CALLS, PREFILL_BOUNDED_ROUTE_CHECKS

    route_metadata = sorted_ids if counts is None else counts
    if route_metadata is None:
        return None
    if (os.environ.get("FLAGOS_P800_PREFILL_MIXED_EXPERT_M") != "1"
            or os.environ.get("FLAGOS_P800_PREFILL_NATIVE_ROUTE_PLAN") != "1"
            or os.environ.get("FLAGOS_P800_PREFILL_TUNED_EXPERT_GEMM") != "1"
            or os.environ.get("FLAGOS_P800_PREFILL_SWIGLU_SDNN") != "1"
            or block_m != 128 or output_dtype != torch.bfloat16
            or activation.device.type != "cuda" or activation.shape != (8192, 2048)
            or gate_w.shape != (128, 1536, 2048) or down_w.shape != (128, 2048, 768)
            or activation.dtype != torch.int8 or gate_w.dtype != torch.int8 or down_w.dtype != torch.int8
            or scale.dtype != torch.float32 or scale.numel() != 8192
            or route_metadata.dtype != torch.int32
            or route_metadata.shape != ((8192 * 8,) if counts is None else (128,))
            or order.shape != (8192 * 8,) or order.dtype != torch.int64
            or any(t.device != activation.device or not t.is_contiguous() or t.data_ptr() % 64
                   for t in (activation, scale, gate_w, gate_scale, down_w, down_scale, route_metadata, order))
            or not raw_prefill_available() or torch.cuda.is_current_stream_capturing()):
        return None

    from .mixed_route_plan import plan_mixed_routes

    device_sizes = None
    if counts is None:
        from . import down_sram_runtime, paired_gate_runtime
        from .route_extents_sorted import bounded_routes_from_sorted, plan_routes_from_sorted

        bounded = (PREFILL_BOUNDED_ROUTE_MODE != "stock" and paired_gate_runtime._mode == "candidate"
                   and down_sram_runtime.ready_for_device_extents())
        if bounded:
            tokens, restore, prefix, device_sizes = bounded_routes_from_sorted(sorted_ids, order)
            if PREFILL_BOUNDED_ROUTE_MODE == "verify":
                import check_prefill_bounded_routes

                check_prefill_bounded_routes.compare(sorted_ids,order,tokens,restore,prefix,device_sizes)
                PREFILL_BOUNDED_ROUTE_CHECKS += 1
            experts, tails = None, None
            PREFILL_BOUNDED_ROUTE_CALLS += 1
        else:
            layout = plan_routes_from_sorted(sorted_ids, order, 512, return_prefix=True)
            if PREFILL_SORTED_ROUTE_MODE == "verify":
                ends = torch.searchsorted(
                    sorted_ids, torch.arange(129, dtype=sorted_ids.dtype, device=sorted_ids.device))
                reference = plan_mixed_routes(ends.diff().int().contiguous(), order, return_prefix=True)
                assert all(torch.equal(a,b) for a,b in zip(layout,reference,strict=True))
            tokens, experts, tails, restore, prefix = layout
        PREFILL_SORTED_ROUTE_CALLS += 1
    else:
        tokens, experts, tails, restore, prefix = plan_mixed_routes(counts, order, return_prefix=True)
    padded = activation.index_select(0, tokens)
    steps = scale.reshape(-1).index_select(0, tokens)
    PREFILL_NATIVE_ROUTE_CALLS += 1
    PREFILL_MIXED_EXPERT_M_CALLS += 1
    if tails is not None:
        PREFILL_MIXED_EXPERT_M_TAILS += tails.numel()
    return _run_padded_experts(padded, steps, gate_w, gate_scale, down_w, down_scale,
                               experts, restore, order, output_dtype, block_m, combine_weights,
                               tail_experts=tails, expert_prefix=prefix, device_sizes=device_sizes)
