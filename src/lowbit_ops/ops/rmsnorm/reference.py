"""Independent reference for Qwen3 BF16 residual RMSNorm and dynamic row quantization."""
import torch


def qwen3_rmsnorm_quant_reference(x, residual, gamma):
    total = x.float() + residual.float()
    unit = (total * torch.rsqrt(total.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    value = (unit.float() * gamma.float()).bfloat16().float()
    scale = value.abs().amax(-1) / 127
    divisor = torch.where(scale > 0, scale, 1.0)
    codes = (value / divisor[:, None]).round().clamp(-127, 127).to(torch.int8)
    return codes, scale, total.bfloat16()
