"""Logical signed INT4 weights and an independent PyTorch reference."""

import torch


def pack_weight_codes(weight_codes):
    """Pack two signed INT4 codes per byte, with the even K index in the low nibble."""
    if weight_codes.ndim != 2 or not all(weight_codes.shape) or weight_codes.dtype != torch.int8:
        raise ValueError("weight_codes must be a non-empty INT8 matrix [N, K]")
    if weight_codes.min().item() < -8 or weight_codes.max().item() > 7:
        raise ValueError("signed INT4 weight codes must lie in [-8, 7]")

    nibbles = (weight_codes & 15).to(torch.uint8)
    even = nibbles[:, ::2]
    odd = torch.zeros_like(even)
    odd[:, :weight_codes.shape[1] // 2] = nibbles[:, 1::2]
    packed = (even | (odd << 4)).contiguous()
    weight_sums = weight_codes.sum(dim=1, dtype=torch.int32).contiguous()
    return packed, weight_sums


def torch_w4a8_reference(activation, weight_codes, weight_scales, activation_scale, zero_point):
    """Compute (A_u8 - z_A) W4^T and restore the activation and weight scales."""
    centered_activation = activation.to(torch.float64) - zero_point
    # FP64 represents these integer products and sums exactly for the supported K.
    accumulator = centered_activation @ weight_codes.to(torch.float64).T
    return accumulator.to(torch.float32) * (weight_scales.to(torch.float32) * activation_scale)


def relative_l2(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError("output and reference shapes differ")
    actual = actual.to(torch.float64)
    expected = expected.to(torch.float64)
    error_norm = torch.linalg.vector_norm(actual - expected).item()
    reference_norm = torch.linalg.vector_norm(expected).item()
    if reference_norm == 0:
        return 0.0 if error_norm == 0 else float("inf")
    return error_norm / reference_norm
