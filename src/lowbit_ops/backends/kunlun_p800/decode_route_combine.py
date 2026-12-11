"""P800 Decode route merge with a BF16 token output."""

import os

import torch

from .p800_decode_combine import combine_decode_routes


def try_decode_route_combine(down, weights):
    mode = os.environ.get("FLAGOS_P800_DECODE_ROUTE_COMBINE", "0")
    if (mode == "0" or down.shape != (8, 2048) or weights.shape != (1, 8)
            or down.dtype != torch.bfloat16 or weights.dtype != torch.float32
            or down.device.type != "cuda" or weights.device != down.device
            or not (down.is_contiguous() and weights.is_contiguous())
            or down.data_ptr() % 64 or weights.data_ptr() % 64):
        return None
    if mode == "tle_1024":
        output = torch.empty((1, 2048), dtype=down.dtype, device=down.device)
        combine_decode_routes[(2,)](down, weights, output, 2048, 1024, enable_fp_fusion=False)
        return output
    if mode in ("native_64", "native_128"):
        from .p800_decode_combine_native import native_combine

        return native_combine(down, weights, int(mode.split("_")[1]))
    raise ValueError(f"Unsupported Decode route combine mode {mode}")
