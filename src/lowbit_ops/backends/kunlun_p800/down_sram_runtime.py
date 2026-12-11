"""Run the independently validated Prefill Down epilogue on the current stream."""
from pathlib import Path

import torch

from launch_sdnn import SdnnKernel

_ENABLED = False
_CALLS = 0
_PACKS = 0
_KERNEL = None
_WEIGHTS = {}
_PREFIX_CHECKS = 0
_WARMUP_SYNC_LEFT = 192


def configure(enabled):
    global _ENABLED, _CALLS, _PREFIX_CHECKS
    _ENABLED = enabled
    _CALLS = 0
    _PREFIX_CHECKS = 0


def stats():
    return {
        "calls": _CALLS,
        "verified_prefixes": _PREFIX_CHECKS,
        "scale_packs": _PACKS,
        "layers": len(_WEIGHTS),
        "scale_bytes": sum(expanded.numel()*expanded.element_size() for _,expanded in _WEIGHTS.values()),
    }


def warmup_diagnostic():
    return _ENABLED and _WARMUP_SYNC_LEFT > 0


def ready_for_device_extents():
    return _ENABLED and not warmup_diagnostic()


def try_down(codes, row_scale, weight, col_scale, owners, tails, expert_prefix, *, device_extents=False):
    global _KERNEL, _CALLS, _PACKS, _WARMUP_SYNC_LEFT, _PREFIX_CHECKS
    if not _ENABLED or (tails is None and not device_extents):
        return None
    assert weight.shape == (128,2048,768)
    assert len(codes.shape) == 2 and codes.shape[1] == 768
    assert codes.dtype == weight.dtype == torch.int8
    assert row_scale.dtype == col_scale.dtype == torch.float32
    if device_extents:
        assert not warmup_diagnostic() and codes.size(0) == 8192 * 8 + 128 * 63
    else:
        assert codes.size(0) == owners.numel()*128 + tails.numel()*64
    payload = (codes,row_scale,weight)
    assert all(t.is_contiguous() and t.data_ptr()%64==0 for t in payload), [
        (tuple(t.shape),tuple(t.stride()),t.data_ptr()%64) for t in payload
    ]
    diagnostic = warmup_diagnostic()
    if diagnostic:
        print("P800_DOWN_WARMUP_ENTER",_CALLS,codes.size(0),owners.numel(),tails.numel(),flush=True)
        torch.cuda.current_stream(codes.device).synchronize()
        print("P800_DOWN_WARMUP_INPUTS_READY",_CALLS,flush=True)
    if _KERNEL is None:
        symbol = "expert_down_route_prefix"
        _KERNEL = SdnnKernel(symbol,Path("/probe")/f"{symbol}.xpubin")
    device = codes.device
    assert expert_prefix.shape == (3,128) and expert_prefix.is_contiguous()
    key = (device,col_scale.data_ptr())
    if key not in _WEIGHTS:
        # The loaded checkpoint is immutable over this benchmark engine's lifetime.
        expanded = col_scale.reshape(128,2048,1).expand(-1,-1,32).contiguous()
        _WEIGHTS[key] = (col_scale,expanded)
        _PACKS += 1
        assert _PACKS <= 48
    expanded = _WEIGHTS[key][1]
    output = torch.empty((codes.size(0),2048),dtype=torch.bfloat16,device=device)
    if diagnostic:
        boundaries = torch.arange(1, 129, dtype=torch.int32, device=device)
        assert torch.equal(expert_prefix[1], torch.searchsorted(owners, boundaries, out_int32=True))
        assert torch.equal(expert_prefix[2], torch.searchsorted(tails, boundaries, out_int32=True))
        _PREFIX_CHECKS += 1
        torch.cuda.current_stream(device).synchronize()
        print("P800_DOWN_WARMUP_PACK_READY",_CALLS,flush=True)

    _KERNEL(codes, weight, expert_prefix, row_scale.reshape(-1), expanded, output, clusters=96)
    if diagnostic:
        torch.cuda.current_stream(device).synchronize()
        print("P800_DOWN_WARMUP_FINISHED",_CALLS,flush=True)
        _WARMUP_SYNC_LEFT -= 1
    _CALLS += 1
    return output

