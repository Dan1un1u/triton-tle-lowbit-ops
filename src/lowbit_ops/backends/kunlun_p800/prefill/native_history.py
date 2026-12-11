"""Experimental native P800 history provider for the 8K/32K tail."""
from functools import lru_cache
from pathlib import Path

import torch

from launch_sdnn import SdnnKernel


@lru_cache(maxsize=4)
def _resources(device, query_rows, tile_keys):
    root = Path(__file__).resolve().parent
    lut = torch.frombuffer(bytearray((root / "exp-table.dat").read_bytes()), dtype=torch.float32).to(device)
    name = {128: "history_ring_tail", 256: "history_ring_wide", 512: "history_ring_deep"}[query_rows]
    if tile_keys == 256:
        name = "history_ring_aligned"
    kernel = SdnnKernel(name, root / f"{name}.xpubin")
    return kernel, lut


def build_native_history(q, k, v, q_panel, k_panel, numerator, denominator, depth=2, query_rows=128, tile_keys=384):
    if k.shape[0] != 4 or k.shape[1] not in (8192, 16384, 24576, 32768) or k.shape[2] != 128 or tuple(q.shape) != (16, 128, 2, 64, 128):
        raise ValueError("The native history trial needs an 8K prefill window and 32K of KV.")
    if q.dtype != torch.int8 or k.dtype != torch.int8 or v.dtype != torch.bfloat16:
        raise TypeError("The native history trial requires INT8 Q/K and BF16 V.")
    if q_panel.dtype != torch.float16 or k_panel.dtype != torch.float16:
        raise TypeError("The scale factor panels must be FP16.")
    if depth not in (1, 2) or not all(x.is_contiguous() for x in (q,k,v,q_panel,k_panel,numerator,denominator)):
        raise ValueError("The native history trial requires packed inputs with one or two live tiles.")
    if query_rows not in (128, 256, 512):
        raise ValueError("query_rows must be 128, 256, or 512")
    kernel, lut = _resources(q.device, query_rows, tile_keys)
    blocks = q.numel() // (128 * query_rows)
    first_history_block = blocks // 16 if k.size(1) == 8192 else 0

    def run():
        for first in range(first_history_block, blocks, 12):
            kernel(q, k, v, q_panel, k_panel, lut, numerator, denominator,
                   depth, blocks, first, k.size(1), clusters=min(12, blocks - first))

    return run
