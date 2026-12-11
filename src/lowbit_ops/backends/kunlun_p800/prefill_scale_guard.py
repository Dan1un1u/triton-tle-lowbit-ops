"""Compute P800 range checks with two data-independent device launch shapes."""
import torch
import triton
import triton.language as tl
from triton.experimental import tle


from . import prefill_scale_guard_entries as entries


@triton.jit
def _scale_chunk_max(q, k, v, scratch, invalid, Q: tl.constexpr,
                     K: tl.constexpr, V: tl.constexpr, NQ: tl.constexpr,
                     NK: tl.constexpr, TILE: tl.constexpr):
    tle.raw.call(entries.p800_scale_chunk_bits, (
        q, k, v, scratch, invalid, tl.program_id(0),
        tl.full((), Q, tl.int32), tl.full((), K, tl.int32), tl.full((), V, tl.int32),
        tl.full((), NQ, tl.int32), tl.full((), NK, tl.int32), tl.full((), TILE, tl.int32),
    ))


@triton.jit
def _scale_guard_mask(scratch, invalid, result, NQ: tl.constexpr, NK: tl.constexpr, NV: tl.constexpr):
    tle.raw.call(entries.p800_scale_mask_bits, (
        scratch, invalid, result, tl.full((), NQ, tl.int32),
        tl.full((), NK, tl.int32), tl.full((), NV, tl.int32),
    ))


def scale_guard_device(q, k, v, tile=8192):
    nq, nk, nv = (triton.cdiv(x.numel(), tile) for x in (q, k, v))
    assert nq + nk + nv <= 512
    result = torch.empty(1, dtype=torch.int32, device=q.device)
    scratch = torch.empty(nq + nk + nv, dtype=torch.int32, device=q.device)
    invalid = torch.empty_like(scratch)
    _scale_chunk_max[(nq + nk + nv,)](
        q.view(torch.int32), k.view(torch.int32), v.view(torch.int32), scratch, invalid,
        q.numel(), k.numel(), v.numel(), nq, nk, tile, enable_fp_fusion=False,
    )
    _scale_guard_mask[(1,)](scratch, invalid, result, nq, nk, nv, enable_fp_fusion=False)
    return result


def try_scale_guard(q, k, v, certify_v_gain):
    if any(x.device != q.device or x.dtype != torch.float32 or not x.is_contiguous()
           or not 0 < x.numel() <= 262144 for x in (q, k, v)):
        return None
    from .down_sram_runtime import stats, warmup_diagnostic

    diagnostic = warmup_diagnostic()
    if diagnostic:
        print("P800_PREFILL_GUARD_ENTER",stats()["calls"],q.shape,k.shape,flush=True)
    if diagnostic:
        torch.cuda.current_stream(q.device).synchronize()
        print("P800_PREFILL_GUARD_INPUTS_READY",stats()["calls"],flush=True)
    mask_device = scale_guard_device(q, k, v)
    if diagnostic:
        torch.cuda.current_stream(q.device).synchronize()
        print("P800_PREFILL_GUARD_DEVICE_READY",stats()["calls"],flush=True)
    mask = int(mask_device.item())
    if diagnostic:
        print("P800_PREFILL_GUARD_DONE",stats()["calls"],mask,flush=True)
    return [bool(mask & (1 << i)) for i in range(5 if certify_v_gain else 4)]
