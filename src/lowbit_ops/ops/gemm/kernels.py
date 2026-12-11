"""Shared W8A8 GEMM interfaces and tensor validation."""
import torch
import triton

from lowbit_ops.families import family_kernels


def scaled_int8_gemm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    output_dtype: torch.dtype = torch.float16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Multiply [M,K] by [N,K] transposed, then apply the W8A8 scales."""
    if activation.ndim != 2 or weight.ndim != 2:
        raise ValueError("activation and weight must have two dimensions")
    if activation.dtype != torch.int8 or weight.dtype != torch.int8:
        raise TypeError("activation and weight must have signed INT8 dtype")
    m, k = activation.shape
    n, weight_k = weight.shape
    if k != weight_k or k <= 0 or n <= 0:
        raise ValueError("activation and weight must share a positive K with positive N")
    for scale, size in ((activation_scale, m), (weight_scale, n)):
        if scale.shape not in ((size,), (size, 1)) or not scale.is_contiguous():
            raise ValueError("scales must be contiguous with one value per row or channel")
        if not scale.is_floating_point():
            raise TypeError("scales must have floating-point dtype")
    if output_dtype not in (torch.float16, torch.bfloat16):
        raise TypeError("output must be FP16 or BF16")
    if out is None:
        out = torch.empty((m, n), device=activation.device, dtype=output_dtype)
    elif out.shape != (m, n) or out.dtype != output_dtype:
        raise ValueError("output must match the requested shape and dtype")
    if any(tensor.device != activation.device for tensor in (weight, activation_scale, weight_scale, out)):
        raise ValueError("all inputs and the output must reside on the same device")
    if m == 0:
        return out

    kernels = family_kernels(__package__, activation.device)
    return kernels.launch_dense(activation, weight, activation_scale, weight_scale, out)


def expert_row_tiles(counts: torch.Tensor, *, block_m: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """Build on-device row and tile offsets for activations sorted by expert."""
    if counts.ndim != 1 or not counts.numel() or counts.dtype != torch.int32 or not counts.is_contiguous():
        raise ValueError("expert counts must be contiguous INT32 [E]")
    offsets = torch.empty((2, counts.numel()), dtype=torch.int32, device=counts.device)
    ends, tile_ends = offsets.unbind()
    kernels = family_kernels(__package__, counts.device)
    kernels._expert_ends[(1,)](counts, ends, tile_ends, counts.numel(), triton.next_power_of_2(counts.numel()), block_m)
    return ends, tile_ends


def grouped_int8_gemm(activation, weight, activation_scale, weight_scale, offsets, *, output_dtype,
                      block_shape=(32, 32, 64), num_stages=None):
    """Calculate one signed INT8 GEMM per expert without copying counts to the host.

    The M rows are in expert order. Weights are [E,N,K] with arbitrary strides.
    Offsets use the same row tile as block_shape.
    """
    m, k = activation.shape
    experts, n, wk = weight.shape
    ends, tile_ends = offsets
    if (activation.dtype != torch.int8 or weight.dtype != torch.int8 or k != wk
            or not activation.is_contiguous() or not activation_scale.is_contiguous()
            or not weight_scale.is_contiguous() or activation_scale.numel() != m
            or weight_scale.numel() != experts * n or ends.numel() != experts or tile_ends.numel() != experts
            or output_dtype not in (torch.float16, torch.bfloat16)):
        raise ValueError("expected expert-sorted INT8 activations and weights with matching row and channel scales")
    out = torch.empty((m, n), device=activation.device, dtype=output_dtype)
    if m:
        kernels = family_kernels(__package__, activation.device)
        kernels.launch_grouped(activation, weight, activation_scale, weight_scale, offsets, out, block_shape, num_stages)
    return out


def indexed_expert_int8_gemm(activation, weight, activation_scale, weight_scale, expert_ids, *, output_dtype):
    """Compute one W8A8 row per route in router order, optionally sharing the input row."""
    if activation.ndim != 2 or weight.ndim != 3 or expert_ids.ndim != 1:
        raise ValueError("expected [M,K], [E,N,K], and [routes] expert IDs")
    m, k = activation.shape
    experts, n, weight_k = weight.shape
    routes = expert_ids.numel()
    if (min(experts, n, k, routes) < 1 or m not in (1, routes) or k != weight_k
            or activation.dtype != torch.int8 or weight.dtype != torch.int8
            or expert_ids.dtype not in (torch.int32, torch.int64) or not expert_ids.is_contiguous()
            or not activation.is_contiguous() or not activation_scale.is_contiguous()
            or not activation_scale.is_floating_point() or not weight_scale.is_floating_point()
            or not weight_scale.is_contiguous() or activation_scale.numel() != m
            or weight_scale.numel() != experts * n or output_dtype not in (torch.float16, torch.bfloat16)):
        raise ValueError("expected local INT8 weights, one scale per row or channel, and valid expert IDs")
    if any(tensor.device != activation.device for tensor in (weight, activation_scale, weight_scale, expert_ids)):
        raise ValueError("all inputs must reside on the same device")
    out = torch.empty((routes, n), device=activation.device, dtype=output_dtype)
    kernels = family_kernels(__package__, activation.device)
    return kernels.launch_indexed(activation, weight, activation_scale, weight_scale, expert_ids, out)
