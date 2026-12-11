"""TianGai W8A8 expert projections with device-resident routing."""

import torch
import triton
import triton.language as tl

from lowbit_ops.ops.swiglu import swiglu_int8
from lowbit_ops.ops.gemm.kernels import expert_row_tiles
from lowbit_ops.ops.gemm.gpu import _can_use_corex_dot4
from .gemv import _corex_dot4


PREFILL_GATE_BLOCK_SHAPE = (256, 256, 64)
PREFILL_GATE_STAGES = 2
PREFILL_GATE_WARPS = 8
PREFILL_DOWN_BLOCK_SHAPE = (128, 128, 64)


@triton.jit
def _route_gemv(
    activation, weight, activation_scale, weight_scale, experts, output,
    N: tl.constexpr, K: tl.constexpr, NUM_EXPERTS: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    BROADCAST_INPUT: tl.constexpr,
):
    route = tl.program_id(1)
    expert = tl.load(experts + route).to(tl.int64)
    active = (expert >= 0) & (expert < NUM_EXPERTS)
    row = 0 if BROADCAST_INPUT else route
    column = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    depth = tl.arange(0, BLOCK_K)
    value = tl.load(activation + row * K + depth, depth < K, 0).to(tl.int32)
    weights = tl.load(
        weight + (expert * N + column[:, None]) * K + depth[None, :],
        active & (column[:, None] < N) & (depth[None, :] < K), 0,
    ).to(tl.int32)
    product = tl.sum(value[None, :] * weights, axis=1).to(tl.float32)
    row_scale = tl.load(activation_scale + row).to(tl.float32)
    channel_scale = tl.load(weight_scale + expert * N + column, active & (column < N), 0).to(tl.float32)
    tl.store(output + route * N + column, product * row_scale * channel_scale, column < N)


@triton.jit
def _route_gemv_dot4(
    activation, weight, activation_scale, weight_scale, experts, output,
    N: tl.constexpr, K: tl.constexpr, NUM_EXPERTS: tl.constexpr, ROUTES: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_WORDS: tl.constexpr, BROADCAST_INPUT: tl.constexpr,
):
    program = tl.program_id(0)
    route = program % ROUTES
    expert = tl.load(experts + route).to(tl.int64)
    active = (expert >= 0) & (expert < NUM_EXPERTS)
    row = 0 if BROADCAST_INPUT else route
    column = program // ROUTES * BLOCK_N + tl.arange(0, BLOCK_N)
    words = tl.arange(0, BLOCK_WORDS)
    value = tl.load(activation.to(tl.pointer_type(tl.int32)) + row * (K // 4) + words, words < K // 4, 0)
    weights = tl.load(
        weight.to(tl.pointer_type(tl.int32)) + (expert * N + column[:, None]) * (K // 4) + words[None, :],
        active & (words[None, :] < K // 4), 0,
    )
    product = tl.sum(_corex_dot4(weights, value[None, :]), axis=1).to(tl.float32)
    row_scale = tl.load(activation_scale + row).to(tl.float32)
    channel_scale = tl.load(weight_scale + expert * N + column, active, 0).to(tl.float32)
    tl.store(output + route * N + column, product * row_scale * channel_scale)


def route_gemv(activation, weight, activation_scale, weight_scale, expert_ids, *, output_dtype,
               broadcast_input):
    """Project a single request's experts in the order of its top-k routes."""
    routes = expert_ids.numel()
    num_experts, n, k = weight.shape
    out = torch.empty((routes, n), device=activation.device, dtype=output_dtype)
    if (routes == 8 and num_experts == 128 and (n, k) in ((768, 2048), (2048, 384))
            and activation.dtype == weight.dtype == torch.int8 and activation.is_contiguous()
            and weight.is_contiguous() and _can_use_corex_dot4(activation, weight)):
        block_n, warps = (2, 1) if k == 2048 else (8, 2)
        _route_gemv_dot4[(n // block_n * routes,)](
            activation, weight, activation_scale, weight_scale, expert_ids, out,
            n, k, num_experts, routes, block_n, triton.next_power_of_2(k // 4), broadcast_input,
            num_warps=warps, enable_fp_fusion=False,
        )
        return out
    block_n = 8 if k >= 1024 else 16
    _route_gemv[(triton.cdiv(n, block_n), routes)](
        activation, weight, activation_scale, weight_scale, expert_ids, out,
        n, k, num_experts, block_n, triton.next_power_of_2(k), broadcast_input, num_warps=4,
    )
    return out


@triton.jit
def _expand_expert_input(activation, scales, routes, expanded, expanded_scales, INPUT_ROWS: tl.constexpr,
                         ROUTED_ROWS: tl.constexpr, WIDTH: tl.constexpr, TOP_K: tl.constexpr,
                         BLOCK_ROWS: tl.constexpr, BLOCK_WIDTH: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    depth = tl.arange(0, BLOCK_WIDTH)
    route = tl.load(routes + rows, rows < ROUTED_ROWS, -1)
    token = route // TOP_K
    valid_route = (route >= 0) & (token < INPUT_ROWS)
    values = tl.load(activation + token[:, None] * WIDTH + depth[None, :],
                     valid_route[:, None] & (depth[None, :] < WIDTH), 0)
    tl.store(expanded + rows[:, None] * WIDTH + depth[None, :], values,
             (rows[:, None] < ROUTED_ROWS) & (depth[None, :] < WIDTH))
    scale = tl.load(scales + token, valid_route, 0.0)
    tl.store(expanded_scales + rows, scale, rows < ROUTED_ROWS)


def expand_expert_input(codes, scales, routes, top_k, *, block_rows=16):
    """Materialize expert-ordered INT8 rows and scales in one launch."""
    input_rows, width = codes.shape
    routed_rows = routes.numel()
    expanded = torch.empty((routed_rows, width), dtype=codes.dtype, device=codes.device)
    expanded_scales = torch.empty((routed_rows, *scales.shape[1:]), dtype=scales.dtype, device=scales.device)
    _expand_expert_input[(triton.cdiv(routed_rows, block_rows),)](
        codes, scales, routes, expanded, expanded_scales, input_rows, routed_rows, width, top_k,
        block_rows, triton.next_power_of_2(width), num_warps=4,
    )
    return expanded, expanded_scales


@triton.jit
def _fill_tile_experts(tile_ends, tile_experts, experts: tl.constexpr, max_tiles: tl.constexpr):
    expert = tl.program_id(0)
    first = tl.load(tile_ends + expert - 1, expert > 0, 0)
    # The extra program marks the unused slots in the fixed launch grid.
    last = tl.load(tile_ends + expert, expert < experts, max_tiles)
    for start in range(first, last, 64):
        tiles = start + tl.arange(0, 64)
        tl.store(tile_experts + tiles, expert, tiles < last)


@triton.jit
def _compute_expert_tile(activation, weight, activation_scale, weight_scale, routes, output,
                         program, expert, start, stop, first_row, m, n,
                         N: tl.constexpr, K: tl.constexpr, SCATTER: tl.constexpr,
                         BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                         WEIGHT_N_CONTIGUOUS: tl.constexpr, DOT_CHECKSUM: tl.constexpr,
                         READ_FULL_TILES: tl.constexpr, TOTAL_ROWS: tl.constexpr,
                         WHOLE_COLUMNS: tl.constexpr):
    if READ_FULL_TILES:
        # Read a full block within the allocation. The final tile can shift
        # back into previous rows, which are masked when writing the result.
        load_row = tl.minimum(first_row, TOTAL_ROWS - BLOCK_M)
        a = tl.make_block_ptr(activation, (TOTAL_ROWS, K), (K, 1),
                              (load_row, 0), (BLOCK_M, BLOCK_K), (1, 0))
    else:
        load_row = first_row
        a = tl.make_block_ptr(activation + start.to(tl.int64) * K, (stop - start, K), (K, 1),
                              (m, 0), (BLOCK_M, BLOCK_K), (1, 0))
    expert_weight = weight + expert.to(tl.int64) * N * K
    if WEIGHT_N_CONTIGUOUS:
        b = tl.make_block_ptr(expert_weight, (K, N), (N, 1), (0, n), (BLOCK_K, BLOCK_N), (1, 0))
    else:
        b = tl.make_block_ptr(expert_weight, (K, N), (1, K), (0, n), (BLOCK_K, BLOCK_N), (0, 1))
    if not DOT_CHECKSUM:
        col = n + tl.arange(0, BLOCK_N)
        if WHOLE_COLUMNS:
            # Overlap the expert scale read with the K loop.
            w_scale = tl.load(weight_scale + expert * N + col).to(tl.float32)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
    for _ in range(K // BLOCK_K):
        if READ_FULL_TILES:
            values = tl.load(a)
        else:
            values = tl.load(a, boundary_check=(0,), padding_option="zero")
        if READ_FULL_TILES and N % BLOCK_N == 0:
            coeffs = tl.load(b)
        else:
            coeffs = tl.load(b, boundary_check=(1,), padding_option="zero")
        accumulator = tl.dot(values, coeffs, accumulator, out_dtype=tl.int32)
        a = tl.advance(a, (0, BLOCK_K))
        b = tl.advance(b, (BLOCK_K, 0))

    row = load_row + tl.arange(0, BLOCK_M)
    active = row < stop
    if READ_FULL_TILES:
        active = active & (row >= first_row)
    if DOT_CHECKSUM:
        if READ_FULL_TILES:
            accumulator = tl.where(active[:, None], accumulator, 0)
        tl.store(output + program, tl.sum(tl.sum(accumulator, axis=1), axis=0))
    else:
        a_scale = tl.load(activation_scale + row, active, 0.0).to(tl.float32)
        if not WHOLE_COLUMNS:
            w_scale = tl.load(weight_scale + expert * N + col, col < N, 0.0).to(tl.float32)
        value = accumulator.to(tl.float32) * a_scale[:, None] * w_scale[None, :]
        if SCATTER:
            out_row = tl.load(routes + row, active, -1)
        else:
            out_row = row
        store_mask = active[:, None] if WHOLE_COLUMNS else active[:, None] & (col[None, :] < N)
        tl.store(output + out_row[:, None] * N + col[None, :], value, store_mask)


@triton.jit
def _expert_block_gemm(activation, weight, activation_scale, weight_scale, routes, row_ends, tile_ends,
                       tile_experts, output,
                       N: tl.constexpr, K: tl.constexpr, EXPERTS: tl.constexpr, SCATTER: tl.constexpr,
                       BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                       COLUMN_MAJOR_TILES: tl.constexpr, WEIGHT_N_CONTIGUOUS: tl.constexpr,
                       DOT_CHECKSUM: tl.constexpr, READ_FULL_TILES: tl.constexpr, TOTAL_ROWS: tl.constexpr,
                       DIRECT_TILE_LOOKUP: tl.constexpr, SHORT_M: tl.constexpr = 0):
    columns = tl.cdiv(N, BLOCK_N)
    program = tl.program_id(0)
    tile = program // columns
    if DIRECT_TILE_LOOKUP:
        expert = tl.load(tile_experts + tile)
    else:
        ends = tl.load(tile_ends + tl.arange(0, EXPERTS))
        expert = tl.sum((tile >= ends).to(tl.int32), axis=0)
    if expert < EXPERTS:
        start = tl.load(row_ends + expert - 1, expert > 0, 0)
        stop = tl.load(row_ends + expert)
        first_tile = tl.load(tile_ends + expert - 1, expert > 0, 0)
        if COLUMN_MAJOR_TILES:
            # Keep the same expert's weight tile in use across its row tiles.
            expert_tiles = tl.load(tile_ends + expert) - first_tile
            local_program = program - first_tile * columns
            m = (local_program % expert_tiles) * BLOCK_M
            n = (local_program // expert_tiles) * BLOCK_N
        else:
            m = (tile - first_tile) * BLOCK_M
            n = program % columns * BLOCK_N
        first_row = start + m
        whole_columns: tl.constexpr = SHORT_M > 0 and N % BLOCK_N == 0
        if SHORT_M and stop - first_row <= SHORT_M:
            _compute_expert_tile(
                activation, weight, activation_scale, weight_scale, routes, output,
                program, expert, start, stop, first_row, m, n,
                N, K, SCATTER, SHORT_M, BLOCK_N, BLOCK_K, WEIGHT_N_CONTIGUOUS,
                DOT_CHECKSUM, READ_FULL_TILES, TOTAL_ROWS, whole_columns,
            )
        else:
            _compute_expert_tile(
                activation, weight, activation_scale, weight_scale, routes, output,
                program, expert, start, stop, first_row, m, n,
                N, K, SCATTER, BLOCK_M, BLOCK_N, BLOCK_K, WEIGHT_N_CONTIGUOUS,
                DOT_CHECKSUM, READ_FULL_TILES, TOTAL_ROWS, whole_columns,
            )


def blocked_expert_gemm(activation, weight, activation_scale, weight_scale, offsets, *, output_dtype,
                        block_shape, num_stages, num_warps=4, output_routes=None, resources=None,
                        column_major_tiles=False, dot_checksum=False, read_full_tiles=False,
                        direct_tile_lookup=False, short_m=0):
    """Use affine block loads for already expert-sorted INT8 rows."""
    rows = activation.size(0)
    experts, n, k = weight.shape
    block_m, block_n, block_k = block_shape
    if experts != triton.next_power_of_2(experts) or k % block_k:
        raise ValueError("the block loads require power-of-two experts and whole K tiles")
    weight_n_contiguous = weight.stride() == (n * k, 1, n)
    if not weight_n_contiguous and not weight.is_contiguous():
        raise ValueError("expected one contiguous weight matrix per expert")
    max_tiles = min(rows, triton.cdiv(rows, block_m) + experts - 1)
    programs = max_tiles * triton.cdiv(n, block_n)
    shape, dtype = ((programs,), torch.int32) if dot_checksum else ((rows, n), output_dtype)
    out = torch.empty(shape, device=activation.device, dtype=dtype)
    routes = output_routes if output_routes is not None else offsets[0]
    tile_experts = offsets[1]
    if direct_tile_lookup:
        tile_experts = torch.empty((max_tiles,), device=activation.device, dtype=torch.int32)
        _fill_tile_experts[(experts + 1,)](offsets[1], tile_experts, experts, max_tiles, num_warps=2)
    kernel = _expert_block_gemm[(programs,)](
        activation, weight, activation_scale, weight_scale, routes, *offsets, tile_experts, out,
        n, k, experts, output_routes is not None, block_m, block_n, block_k, column_major_tiles,
        weight_n_contiguous, dot_checksum, read_full_tiles and rows >= block_m, rows, direct_tile_lookup, short_m,
        num_warps=num_warps, num_stages=num_stages,
    )
    if resources is not None:
        resources.update(registers=kernel.n_regs, spills=kernel.n_spills, shared_bytes=kernel.metadata.shared,
                         int8_mma="matrix.mad.i32" in kernel.asm.get("llir", ""))
        if resources.get("record_io_lowering") and "memory_ir" not in resources:
            ttgir = kernel.asm.get("ttgir", "")
            resources["memory_ir"] = [
                line.strip() for line in ttgir.splitlines()
                if any(op in line for op in ("tt.load", "ttg.async_copy_global_to_local", "ttg.local_load"))
            ]
    return out


def expert_products(layer, codes, scales, expert_ids, route_indices, *, output_dtype):
    """Use the TianGai kernels for the fixed Qwen3 decode and prefill batches."""
    gate_weight, down_weight = layer.w13_weight, layer.w2_weight
    gate_scale, down_scale = layer.w13_weight_scale, layer.w2_weight_scale
    rows = codes.size(0)
    if (
        codes.device.type != "cuda" or rows not in (1, 8192) or codes.shape != (rows, 2048)
        or torch.cuda.get_device_name(codes.device) != "Iluvatar BI-V150"
        or layer.global_num_experts != 128 or expert_ids.shape != (rows, 8)
        or gate_weight.shape != (128, 768, 2048) or down_weight.shape != (128, 2048, 384)
        or any(t.dtype != torch.int8 for t in (codes, gate_weight, down_weight))
        or any(not t.is_floating_point() for t in (scales, gate_scale, down_scale))
        or any(t.device != codes.device for t in (scales, gate_weight, down_weight, gate_scale, down_scale, expert_ids))
        or any(not t.is_contiguous() for t in (codes, scales, gate_weight, down_weight, gate_scale, down_scale))
        or gate_scale.numel() != 128 * 768 or down_scale.numel() != 128 * 2048
        or scales.shape not in ((rows,), (rows, 1)) or expert_ids.dtype != torch.int32 or not expert_ids.is_contiguous()
        or output_dtype not in (torch.bfloat16, torch.float16)
    ):
        return None
    if rows == 1:
        gate_up = route_gemv(codes, gate_weight, scales, gate_scale, expert_ids, output_dtype=output_dtype,
                             broadcast_input=True)
        hidden, row_scales = swiglu_int8(gate_up)
        return route_gemv(hidden, down_weight, row_scales, down_scale, expert_ids, output_dtype=output_dtype,
                          broadcast_input=False)

    _, routes, sizes, _ = route_indices(expert_ids, layer.global_num_experts)
    routes = routes.reshape(-1).contiguous()
    if routes.numel() != rows * 8 or routes.dtype not in (torch.int32, torch.int64):
        return None
    expert_codes, expert_scales = expand_expert_input(codes, scales, routes, 8)
    gate_offsets = expert_row_tiles(sizes, block_m=PREFILL_GATE_BLOCK_SHAPE[0])
    gate_up = blocked_expert_gemm(expert_codes, gate_weight, expert_scales, gate_scale, gate_offsets,
                                 output_dtype=output_dtype, block_shape=PREFILL_GATE_BLOCK_SHAPE,
                                 num_stages=PREFILL_GATE_STAGES, num_warps=PREFILL_GATE_WARPS,
                                 read_full_tiles=True, direct_tile_lookup=True, short_m=128)
    hidden, row_scales = swiglu_int8(gate_up)
    down_offsets = expert_row_tiles(sizes, block_m=PREFILL_DOWN_BLOCK_SHAPE[0])
    return blocked_expert_gemm(hidden, down_weight, row_scales, down_scale, down_offsets,
                               output_dtype=output_dtype, block_shape=PREFILL_DOWN_BLOCK_SHAPE, num_stages=1,
                               output_routes=routes, read_full_tiles=True)
