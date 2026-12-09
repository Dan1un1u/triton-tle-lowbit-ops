"""Launch the S5000 fused post-projection writer from the paged Attention call."""
from contextvars import ContextVar
import ctypes
import os
from dataclasses import dataclass
from functools import cache
from .native import library_path

import torch

from lowbit_ops.ops.attention.cache import _empty_token_rows


@dataclass(frozen=True)
class WritebackInputs:
    attention: object
    qkv: torch.Tensor
    positions: torch.Tensor
    cos_sin_cache: torch.Tensor
    q_weight: torch.Tensor
    k_weight: torch.Tensor
    eps: float

    def normalize(self, query, key):
        from vllm_musa.jit_kernel.csrc.norm import fused_qk_rmsnorm_mrope

        rows = self.qkv.size(0)
        return fused_qk_rmsnorm_mrope(
            query.view(rows, 32, 128), key.view(rows, 4, 128), self.q_weight,
            self.k_weight, self.positions[None, :].expand(3, rows), self.cos_sin_cache,
            True, 24, 20, 20, False, self.eps, False,
        )


pending = ContextVar("flagos_s5000_qkv_writeback", default=None)
use_tiled_v = os.environ.get("FLAGOS_S5000_QKV_V_PAGE_TILE", "0") == "1"


def tiled_v_enabled(rows):
    return use_tiled_v and rows == 8192


@cache
def _entry(tiled_v, head_major_scales, head_major_key=False):
    name = "native_qkv_writeback_v_page_tile" if tiled_v else "native_qkv_writeback_kernel"
    suffix = "_scale_order" if head_major_scales else ""
    if head_major_key:
        suffix += "_key_order"
    filename = f"{name}{suffix}.so"
    library = ctypes.CDLL(str(library_path(filename)))
    launch = library.flagos_qk_writeback
    launch.argtypes = ([ctypes.c_void_p] * 12 + [ctypes.c_int] + [ctypes.c_int64] * 6
                       + [ctypes.c_float, ctypes.c_void_p])
    launch.restype = ctypes.c_int
    return launch


def write(inputs, query, slots, k_pages, v_pages, *, head_major_scales=False):
    rows = query.size(0)
    if (
        inputs.qkv.shape != (rows, 5120) or not inputs.qkv.is_contiguous()
        or inputs.qkv.dtype != torch.bfloat16 or query.shape != (rows, 32, 128)
        or slots.shape != (rows,) or slots.dtype != torch.int64 or not slots.is_contiguous()
        or slots.device != query.device or inputs.qkv.device != query.device
        or inputs.q_weight.shape != (128,) or inputs.k_weight.shape != (128,)
        or not inputs.q_weight.is_contiguous() or not inputs.k_weight.is_contiguous()
        or not inputs.cos_sin_cache.is_contiguous()
        or k_pages.bits != 8 or v_pages.bits != 8
        or not k_pages.page_strided or not v_pages.page_strided
        or k_pages.page_transposed or not v_pages.page_transposed
        or k_pages.codes.shape[1:] != (64, 4, 128) or v_pages.codes.shape != k_pages.codes.shape
    ):
        return None

    tiled = tiled_v_enabled(rows)
    if k_pages.page_head_major and tiled == head_major_scales:
        return None
    out = _empty_token_rows(query, 8)
    stream = torch.musa.current_stream(query.device)
    handle = getattr(stream, "musa_stream", None)
    if handle is None:
        handle = stream.cuda_stream
    buffers = (
        inputs.qkv, inputs.q_weight, inputs.k_weight, inputs.positions, inputs.cos_sin_cache, slots,
        out.codes, out.scales, k_pages.codes, k_pages.scales, v_pages.codes, v_pages.scales,
    )
    status = _entry(tiled, head_major_scales, k_pages.page_head_major)(
        *(tensor.data_ptr() for tensor in buffers), rows, inputs.qkv.stride(0),
        k_pages.codes.size(0) * 64, k_pages.codes.stride(0), k_pages.scales.stride(0),
        v_pages.codes.stride(0), v_pages.scales.stride(0), inputs.eps, handle,
    )
    if status:
        raise RuntimeError(f"S5000 fused QKV writeback launch failed with MUSA status {status}")
    return out
