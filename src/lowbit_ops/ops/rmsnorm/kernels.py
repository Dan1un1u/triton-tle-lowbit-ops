"""Qwen3 RMSNorm input/output contract and launch geometry."""
import torch
import triton

from lowbit_ops.families import family_kernels


def rmsnorm_heads_bf16(x, gamma, eps):
    """Normalize BF16 query or key heads directly from a projection view."""
    if (x.ndim != 3 or x.shape[-1] != 128 or x.stride(-1) != 1 or x.dtype != torch.bfloat16
            or gamma.shape != (128,) or gamma.device != x.device or gamma.dtype != x.dtype):
        raise ValueError("expected BF16 [tokens,heads,128] with a contiguous last dimension and matching weights")
    rows = x.numel() // 128
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        kernels = family_kernels(__package__, x.device)
        kernels._rmsnorm_heads[(triton.cdiv(rows, 8),)](
            x, gamma.contiguous(), out, x.size(1), x.stride(0), x.stride(1), rows, 8, eps,
            num_warps=4, enable_fp_fusion=False,
        )
    return out


def qwen3_rmsnorm_quant(x, residual, gamma, *, out=None):
    """Return INT8 codes, FP32 token scales and the updated BF16 residual."""
    if x.ndim != 2 or x.shape[1] != 2048 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("x must be contiguous BF16 [M,2048]")
    rows, width = x.shape
    for tensor, shape in ((residual, x.shape), (gamma, (width,))):
        if (tensor.shape != shape or tensor.dtype != x.dtype or tensor.device != x.device
                or not tensor.is_contiguous()):
            raise ValueError("residual and gamma must match the Qwen3 BF16 layout and device")

    spec = ((x.shape, torch.int8), ((rows,), torch.float32), (x.shape, x.dtype))
    if out is None:
        out = tuple(torch.empty(shape, dtype=dtype, device=x.device) for shape, dtype in spec)
    elif len(out) != len(spec) or any(
        tensor.shape != shape or tensor.dtype != dtype or tensor.device != x.device or not tensor.is_contiguous()
        for tensor, (shape, dtype) in zip(out, spec)
    ):
        raise ValueError("out must be contiguous INT8 [M,2048], FP32 [M] and BF16 [M,2048] on the input device")
    if rows:
        kernels = family_kernels(__package__, x.device)
        kernels._rmsnorm[(rows,)](x, residual, gamma, *out, None, width, 1e-6, True, True, False,
                          num_warps=4, enable_fp_fusion=False)
    return out


def rmsnorm_bf16(x, gamma, eps, *, residual=None, quantize=False, pack_codes=False, num_warps=4):
    """Return BF16 normalized data, residual and optional per-row INT8 data."""
    width = x.shape[-1]
    if x.dtype != torch.bfloat16 or width not in (128, 2048) or gamma.shape != (width,) or gamma.dtype != x.dtype:
        raise ValueError("RMSNorm expects BF16 inputs with a Qwen3 head or hidden width")
    if residual is not None and (residual.shape != x.shape or residual.dtype != x.dtype):
        raise ValueError("the RMSNorm residual must have the same shape and dtype")
    rows = x.numel() // width
    out = torch.empty_like(x, memory_format=torch.contiguous_format)
    next_residual = torch.empty_like(out) if residual is not None else None
    codes = torch.empty((rows, width), device=x.device, dtype=torch.int8) if quantize else None
    scales = torch.empty(rows, device=x.device, dtype=torch.float32) if quantize else None
    if rows:
        kernels = family_kernels(__package__, x.device)
        kernels._rmsnorm[(rows,)](x.contiguous(), residual.contiguous() if residual is not None else None,
                          gamma.contiguous(), codes, scales, next_residual, out,
                          width, eps, residual is not None, quantize, True, pack_codes,
                          num_warps=num_warps, enable_fp_fusion=False)
    return out, next_residual, (codes, scales) if quantize else None
