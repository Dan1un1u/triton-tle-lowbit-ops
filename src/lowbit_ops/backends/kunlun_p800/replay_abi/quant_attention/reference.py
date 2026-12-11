"""Independent PyTorch references for the declared INT4/INT8 contracts."""

import math

import torch

from .tensors import QuantizedRows, attention_shape, dequantize_rows, unpack_rows, validate_lengths


LOG2_E = math.log2(math.e)


def softmax_reference(
    logits: QuantizedRows, *, lengths: torch.Tensor | None = None, output_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Apply PyTorch Softmax to the same dequantized input, with zero for empty rows."""
    validate_lengths(logits, lengths)
    scores = dequantize_rows(logits)
    if lengths is None:
        return torch.softmax(scores, dim=-1).to(output_dtype)
    valid = torch.arange(logits.width, device=scores.device) < lengths.unsqueeze(-1)
    scores = scores.masked_fill(~valid, -float("inf"))
    return torch.softmax(scores, dim=-1).masked_fill(~valid, 0).to(output_dtype)


def log2_softmax_reference(
    logits: QuantizedRows, *, lengths: torch.Tensor | None = None,
    legacy_exp15: bool = False, output_dtype: torch.dtype = torch.float32, nr64: bool = False,
) -> torch.Tensor:
    """Round max-relative distances in log2 units and normalize power-of-two weights."""
    validate_lengths(logits, lengths)
    codes = unpack_rows(logits).to(torch.int32)
    if lengths is None:
        maximum = codes.amax(dim=-1, keepdim=True)
        valid = True
    else:
        columns = torch.arange(logits.width, device=codes.device)
        valid = columns < lengths.unsqueeze(-1)
        maximum = codes.masked_fill(~valid, -128).amax(dim=-1, keepdim=True)
    distance = (maximum - codes).clamp_min(0) * (logits.scales.unsqueeze(-1) * LOG2_E)
    exponent = (distance + 0.5).floor()
    if nr64:
        if logits.width >= 65536:
            raise ValueError("NR64 needs a 15-bit weight sum below 2**31")
        if lengths is None:
            valid = torch.ones_like(codes, dtype=torch.bool)
        return _nr64_reference(exponent.clamp_max(15), valid).to(codes.device, output_dtype)
    if legacy_exp15:
        exponent = exponent.clamp_max(15)
    weights = torch.where(exponent <= 126, torch.exp2(-exponent), 0.0) * valid
    denominator = weights.sum(dim=-1, keepdim=True).clamp_min(1)
    return (weights / denominator).to(output_dtype)


def _nr64_reference(exponent: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    exponent = exponent.to(device="cpu", dtype=torch.int64)
    valid = valid.cpu()
    weights = (1 << (15 - exponent)).masked_fill(~valid, 0)
    total = weights.sum(dim=-1, keepdim=True).clamp_min(1)
    _, frexp_exponent = torch.frexp(total.to(torch.float64))
    leading = frexp_exponent.to(torch.int64) - 1
    normalized = total << (30 - leading)
    midpoints = 1.0 + (torch.arange(64, dtype=torch.float64) + 0.5) / 64.0
    seeds = torch.round((1 << 30) / midpoints).to(torch.int64)
    reciprocal = seeds[(normalized - (1 << 30)) >> 24]
    reciprocal = (reciprocal * ((2 << 30) - ((normalized * reciprocal) >> 30))) >> 30
    shift = 30 + leading
    probabilities = (255 * weights * reciprocal + (1 << (shift - 1))) >> shift
    return probabilities.to(torch.float64) / 255.0


def _fp16_pv_numerator(scores, values, v_scales, block_keys, keys_per_split, fold_value_scale,
                       dequantize_value, pv_dtype):
    """Round each PV operand at its online Softmax anchor, then align partials."""
    keys = scores.shape[-1]
    padded_keys = math.ceil(keys / block_keys) * block_keys
    padded_scores = torch.nn.functional.pad(scores, (0, padded_keys - keys), value=-torch.inf)
    score_tiles = padded_scores.unflatten(-1, (-1, block_keys))
    maxima = score_tiles.amax(dim=-1)
    tiles_per_split = (keys_per_split or padded_keys) // block_keys
    anchors = torch.cat([part.cummax(dim=-1).values for part in maxima.split(tiles_per_split, dim=-1)], dim=-1)
    finite_anchors = torch.where(torch.isfinite(anchors), anchors, 0.0)
    probabilities = torch.exp2(score_tiles - finite_anchors[..., None])
    if not fold_value_scale and not dequantize_value:
        scales = torch.nn.functional.pad(v_scales, (0, padded_keys - keys)).unflatten(-1, (-1, block_keys))
        probabilities = probabilities * scales[:, :, None, :, :]
    values = torch.nn.functional.pad(values, (0, 0, 0, padded_keys - keys)).unflatten(-2, (-1, block_keys))
    products = torch.einsum("bhqtk,bhtkd->bhqtd", probabilities.to(pv_dtype).float(), values.to(pv_dtype).float())
    relative = torch.exp2(anchors - scores.amax(dim=-1, keepdim=True))
    numerator = (products * relative[..., None]).sum(dim=-2)
    if fold_value_scale:
        numerator *= v_scales[:, :, :1, None]
    return numerator


def attention_reference(
    q: QuantizedRows, k: QuantizedRows, v: QuantizedRows, *,
    causal: bool = False, query_start: int | None = None,
    softmax_scale: float | None = None, log2: bool = False, pv_int8: bool = True,
    block_keys: int = 64, row_chunk: int = 128, output_dtype: torch.dtype = torch.float32,
    fp16_pv_operands: bool = False, keys_per_split: int | None = None, fold_value_scale: bool = False,
    dequantize_value: bool = False,
    fixed_shift_bf16: bool = False, bf16_pv: bool = False, fixed_shift_fp16: bool = False,
    fixed_pv_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate QK and PV on independently materialized rows of attention scores."""
    if dequantize_value and (not fp16_pv_operands or pv_int8 or fold_value_scale):
        raise ValueError("pre-dequantized V requires FP16 PV operands and unfolded scales")
    batch, heads, kv_heads, queries, keys, query_start = attention_shape(q, k, v, causal, query_start)
    scale = q.width ** -0.5 if softmax_scale is None else softmax_scale
    q_codes = unpack_rows(q).float()
    k_codes = unpack_rows(k).float()
    v_codes = unpack_rows(v).float()
    head_map = torch.arange(heads, device=q.codes.device) // (heads // kv_heads)
    k_codes, v_codes = k_codes[:, head_map], v_codes[:, head_map]
    k_scales, v_scales = k.scales[:, head_map], v.scales[:, head_map]
    pv_dtype = torch.bfloat16 if fixed_shift_bf16 or bf16_pv else torch.float16
    if dequantize_value:
        v_codes = (v_codes * v_scales[..., None]).to(pv_dtype).float()
    out = torch.empty((batch, heads, queries, v.width), device=q.codes.device, dtype=output_dtype)
    cols = torch.arange(keys, device=q.codes.device)
    padded_keys = math.ceil(keys / block_keys) * block_keys
    if pv_int8:
        tiled_v = torch.nn.functional.pad(v_codes, (0, 0, 0, padded_keys - keys))
        tiled_v = tiled_v.reshape(batch, heads, -1, block_keys, v.width)

    for start in range(0, queries, row_chunk):
        stop = min(queries, start + row_chunk)
        scores = q_codes[:, :, start:stop] @ k_codes.transpose(-1, -2)
        scores = scores * (q.scales[:, :, start:stop, None] * k_scales[:, :, None, :] * (scale * LOG2_E))
        if log2:
            scores = (scores + 0.5).floor()
        if causal:
            positions = torch.arange(start + query_start, stop + query_start, device=q.codes.device)
            scores = scores.masked_fill(cols > positions[:, None], -torch.inf)
        score_delta = scores - scores.amax(dim=-1, keepdim=True)
        weights = torch.exp2(score_delta)
        if log2:
            weights = weights.masked_fill(score_delta < -126, 0)
        denominator = weights.sum(dim=-1, keepdim=True)
        if fixed_shift_bf16:
            static_weights = torch.exp2(scores)
            denominator = static_weights.sum(dim=-1, keepdim=True)
            numerator = static_weights.bfloat16().float() @ v_codes
        elif fixed_shift_fp16:
            static_weights = torch.exp2(scores - 4.0)
            denominator = static_weights.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
            numerator = static_weights.half().float() @ v_codes
        elif pv_int8:
            weighted = weights * v_scales[:, :, None, :]
            weighted = torch.nn.functional.pad(weighted, (0, padded_keys - keys))
            weighted = weighted.reshape(batch, heads, stop - start, -1, block_keys)
            p_scale = weighted.amax(dim=-1, keepdim=True) / 255
            safe_scale = p_scale.clamp_min(1.0e-30)
            p_codes = (weighted / safe_scale + 0.5).floor().clamp(0, 255)
            tile_outputs = torch.einsum("bhmtn,bhtnd->bhmtd", p_codes, tiled_v)
            numerator = (tile_outputs * p_scale).sum(dim=-2)
        elif fp16_pv_operands:
            numerator = _fp16_pv_numerator(scores, v_codes, v_scales, block_keys, keys_per_split,
                                           fold_value_scale, dequantize_value, pv_dtype)
        else:
            numerator = (weights * v_scales[:, :, None, :]) @ v_codes
        result = numerator / denominator
        if fixed_pv_rows is not None:
            static = torch.exp2(scores - 4.0)
            static_denominator = static.sum(dim=-1, keepdim=True)
            static_numerator = static.clamp_max(32768).half().float() @ v_codes
            static_result = static_numerator / static_denominator.clamp_min(torch.finfo(torch.float32).tiny)
            result = torch.where(fixed_pv_rows[:, :, start:stop, None], static_result, result)
        out[:, :, start:stop] = result.to(output_dtype)
    return out


def relative_l2(result: torch.Tensor, reference: torch.Tensor) -> float:
    actual, expected = result.float(), reference.float()
    difference = torch.linalg.vector_norm(actual - expected)
    norm = torch.linalg.vector_norm(expected)
    return (difference / norm.clamp_min(torch.finfo(torch.float32).tiny)).item()
