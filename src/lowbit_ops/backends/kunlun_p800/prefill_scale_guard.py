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


@triton.jit
def _scale_with_prefix(q, k, v, scratch, invalid, values, gains, Q:tl.constexpr,
                       K:tl.constexpr, V:tl.constexpr, NQ:tl.constexpr, NK:tl.constexpr, TILE:tl.constexpr):
    tle.raw.call(entries.p800_scale_and_prefix, (
        q,k,v,scratch,invalid,tl.program_id(0),tl.full((),Q,tl.int32),
        tl.full((),K,tl.int32),tl.full((),V,tl.int32),tl.full((),NQ,tl.int32),
        tl.full((),NK,tl.int32),tl.full((),TILE,tl.int32),values,gains,
    ))


def prefix_workspace(steps, values):
    from pv_features import PAGE_GAIN, POLICY
    if not PAGE_GAIN or steps.shape not in ((4,24576),(4,32768)):
        return None
    assert steps.is_contiguous() and values.is_contiguous() and values.shape==(*steps.shape,128)
    assert values.dtype==torch.bfloat16 and steps.dtype==torch.float32
    return steps.new_empty(12 if POLICY else 8)


def scale_guard_device(q, k, v, tile=8192, *, values=None, prefix=None):
    nq, nk, nv = (triton.cdiv(x.numel(), tile) for x in (q, k, v))
    assert nq + nk + nv <= 512
    result = torch.empty(1, dtype=torch.int32, device=q.device)
    scratch = torch.empty(nq + nk + nv, dtype=torch.int32, device=q.device)
    invalid = torch.empty_like(scratch)
    if prefix is not None:
        assert v.shape in ((4,24576),(4,32768)) and tile==8192
        assert values is not None and values.is_contiguous() and values.shape==(*v.shape,128)
        assert values.dtype==torch.bfloat16 and prefix.numel()>=8
        _scale_with_prefix[(nq+nk+nv+4,)](
            q.view(torch.int32),k.view(torch.int32),v.view(torch.int32),scratch,invalid,
            values.view(torch.int32),prefix,q.numel(),k.numel(),v.numel(),nq,nk,tile,enable_fp_fusion=False)
    else:
        _scale_chunk_max[(nq + nk + nv,)](
            q.view(torch.int32), k.view(torch.int32), v.view(torch.int32), scratch, invalid,
            q.numel(), k.numel(), v.numel(), nq, nk, tile, enable_fp_fusion=False,
        )
    _scale_guard_mask[(1,)](scratch, invalid, result, nq, nk, nv, enable_fp_fusion=False)
    return result


def try_scale_guard(q, k, v, certify_v_gain, *, values=None, prefix=None):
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
    mask_device = scale_guard_device(q, k, v, values=values, prefix=prefix)
    if diagnostic:
        torch.cuda.current_stream(q.device).synchronize()
        print("P800_PREFILL_GUARD_DEVICE_READY",stats()["calls"],flush=True)
    mask = int(mask_device.item())
    if diagnostic:
        print("P800_PREFILL_GUARD_DONE",stats()["calls"],mask,flush=True)
    return [bool(mask & (1 << i)) for i in range(5 if certify_v_gain else 4)]
