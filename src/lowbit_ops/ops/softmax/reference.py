"""Independent PyTorch references for the declared INT4/INT8 contracts."""

import math

import torch

from lowbit_ops.quantization.tensors import QuantizedRows, attention_shape, dequantize_rows, unpack_rows, validate_lengths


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
