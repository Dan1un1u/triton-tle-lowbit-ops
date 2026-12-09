"""Packed signed-byte GEMV for batch-one BW1000 W8A8 Decode."""

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_gemv(
    X, W, XS, WS, Experts, Out, N: tl.constexpr, K: tl.constexpr,
    ROUTED: tl.constexpr, SHARED_X: tl.constexpr, BLOCK_N: tl.constexpr,
    WORD_TILE: tl.constexpr, DOT4: tl.constexpr, PAIRED_GATE_COLUMNS: tl.constexpr,
):
    route = tl.program_id(1)
    if ROUTED:
        expert = tl.load(Experts + route).to(tl.int32)
    else:
        expert = 0
    row = 0 if SHARED_X else route
    col = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    if PAIRED_GATE_COLUMNS:
        # Dispatch in physical order and write the original Gate/Up column order.
        pair = col // (2 * PAIRED_GATE_COLUMNS)
        half = (col // PAIRED_GATE_COLUMNS) % 2
        logical_col = pair * PAIRED_GATE_COLUMNS + half * (N // 2) + col % PAIRED_GATE_COLUMNS
    else:
        logical_col = col
    word = tl.arange(0, WORD_TILE)
    xp = X.to(tl.pointer_type(tl.int32)) + row * (K // 4) + word
    wp = W.to(tl.pointer_type(tl.int32)) + (expert * N + col[:, None]) * (K // 4) + word[None, :]
    accum = tl.zeros((BLOCK_N, WORD_TILE), tl.int32)
    SEGMENTS: tl.constexpr = (K // 4 + WORD_TILE - 1) // WORD_TILE
    for segment in tl.static_range(SEGMENTS):
        offset = segment * WORD_TILE
        x = tl.load(xp + offset, offset + word < K // 4, 0)
        w = tl.load(wp + offset, (col[:, None] < N) & (offset + word[None, :] < K // 4), 0)
        if DOT4:
            accum = tl.inline_asm_elementwise(
                "v_dot4_i32_i8 $0, $1, $2, $3",
                constraints="=v,v,v,v", args=[w, x[None, :], accum],
                dtype=tl.int32, is_pure=True, pack=1,
            )
        else:
            for bit in tl.static_range(0, 32, 8):
                xb = (x << (24 - bit)) >> 24
                wb = (w << (24 - bit)) >> 24
                accum += wb * xb[None, :]
    scale_x = tl.load(XS + row).to(tl.float32)
    scale_w = tl.load(WS + expert * N + col, col < N, 0).to(tl.float32)
    result = tl.sum(accum, axis=1).to(tl.float32) * scale_x * scale_w
    tl.store(Out + route * N + logical_col, result, col < N)


def packed_decode_gemv(x, weight, xs, ws, *, expert_ids=None, output_dtype, out=None,
                       block_n=4, word_tile=256, num_warps=4, dot4=True, paired_gate_columns=0):
    """Multiply existing INT8 rows, keeping per-row and per-channel FP32 scales."""
    routed = expert_ids is not None
    n, k = weight.shape[-2:]
    routes = expert_ids.numel() if routed else 1
    if (x.ndim != 2 or x.shape[1] != k or x.size(0) not in (1, routes)
            or weight.ndim != (3 if routed else 2)
            or x.dtype != torch.int8 or weight.dtype != torch.int8 or k % 4):
        raise ValueError("expected packed-shape INT8 Decode projections")
    if not all(t.device == x.device and t.is_contiguous() for t in (x, weight, xs, ws)):
        raise ValueError("Decode matrices and scales must be contiguous on one device")
    if xs.numel() != x.size(0) or ws.numel() != weight.numel() // k:
        raise ValueError("unexpected Decode scale shape")
    if routed and (expert_ids.shape != (routes,) or expert_ids.device != x.device
                   or not expert_ids.is_contiguous() or expert_ids.dtype not in (torch.int32, torch.int64)):
        raise ValueError("expected contiguous integer expert IDs")
    if paired_gate_columns and (not routed or (n, k) != (1536, 2048) or paired_gate_columns != 128):
        raise ValueError("paired Gate/Up needs routed Qwen3 TP1 weights with paired 128-column tiles")
    if out is None:
        out = torch.empty((routes, n), device=x.device, dtype=output_dtype)
    elif out.shape != (routes, n) or out.dtype != output_dtype or out.device != x.device or not out.is_contiguous():
        raise ValueError("Decode output shape, device or dtype mismatch")
    _decode_gemv[(triton.cdiv(n, block_n), routes)](
        x, weight, xs, ws, expert_ids if routed else xs, out, n, k, routed,
        x.size(0) == 1, block_n, word_tile, dot4, paired_gate_columns,
        num_warps=num_warps, num_stages=1, enable_fp_fusion=False,
    )
    return out
