"""P800 full-K QKV for the fixed 8K Prefill shape."""
import os
from pathlib import Path
import time

import torch

from launch_sdnn import SdnnKernel

MODE = "stock"
_native = None
_unit = None
_scales = {}
_calls = {}
_checks = {}
_errors = {}
_bit_exact = {}
_trace = False
_saved_scale = False


def configure(mode, trace=False):
    global MODE, _trace
    if mode not in ("stock", "candidate", "verify"):
        raise ValueError(mode)
    MODE = mode
    _trace = trace
    _calls.clear()
    _checks.clear()
    _errors.clear()
    _bit_exact.clear()


def stats():
    return dict(calls=dict(_calls), checks=dict(_checks),
                max_relative_l2=dict(_errors), bit_exact=dict(_bit_exact), scaled_layers=len(_scales))


def count(kind):
    _calls[kind] = _calls.get(kind, 0) + 1


def trace_first_candidate():
    return _trace and _calls.get("qkv", 0) == 1


def checkpoint(label, device):
    if not trace_first_candidate():
        return
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    before = time.monotonic()
    print("P800_QSCALE_WAIT", label, flush=True)
    while not event.query():
        if time.monotonic() - before >= 8:
            print("P800_QSCALE_TIMEOUT", label, flush=True)
            os._exit(73)
        time.sleep(0.001)
    print("P800_QSCALE_READY", label, time.monotonic() - before, flush=True)


def pack_query_scale(scales, factor):
    global _saved_scale
    if MODE == "stock":
        if _trace and not _saved_scale:
            cpu = scales.detach().cpu()
            torch.save({"scales": cpu, "multiplier": factor}, "/probe/qscale-live.pt")
            _saved_scale = True
        return scales.transpose(0, 1).contiguous() * factor
    checkpoint("scale_input_ready", scales.device)
    if os.environ["P800_QSCALE_TRIAL_MODE"] == "split":
        transposed = scales.transpose(0, 1).contiguous()
        checkpoint("after_scale_transpose", scales.device)
        result = transposed * factor
        checkpoint("after_scale_multiply", scales.device)
    else:
        from .query_scale_native import prepare_query_scale_native

        result = prepare_query_scale_native(scales, factor, groups=32)
        checkpoint("after_fused_scale", scales.device)
    count("qscale")
    if MODE == "verify" or trace_first_candidate():
        expected = scales.detach().cpu().transpose(0, 1).contiguous() * factor
        actual = result.detach().cpu()
        bit_errors = int((expected.view(torch.int32) != actual.view(torch.int32)).sum())
        if trace_first_candidate():
            print("P800_LIVE_QSCALE_PROOF", bit_errors, "of", actual.numel(),
                  "reference_max", float(expected.abs().max()), "observed_max",
                  float(actual.abs().max()), "nonfinite", int((~actual.isfinite()).sum()), flush=True)
        assert bit_errors == 0, ("FP32 query scale writeback", bit_errors)
        if MODE == "verify":
            _checks["qscale"] = _checks.get("qscale", 0) + 1
    return result


def try_qkv(a, w, sa, sw, out):
    global _native, _unit
    if (a.dtype != torch.int8 or w.dtype != torch.int8 or out.dtype != torch.bfloat16
            or sa.dtype != torch.float32 or sw.dtype != torch.float32
            or sa.numel() != 8192 or sw.numel() != 5120
            or not sa.is_contiguous() or not sw.is_contiguous()):
        return False
    if _native is None:
        symbol = "dense_qkv_exact_scale"
        _native = SdnnKernel(symbol, Path("/probe") / f"{symbol}.xpubin")
        _unit = torch.ones((80, 32), dtype=torch.float32, device=out.device)
    key = (sw.device, sw.data_ptr())
    entry = _scales.get(key)
    if entry is None:
        # The inference worker retains the immutable checkpoint tensor.
        entry = (sw, (sw.reshape(-1) * 160000.0).contiguous())
        _scales[key] = entry
    _native(a, w, sa.reshape(-1), entry[1], out, _unit, 0, 0, clusters=24, cores=8)
    count("qkv")
    checkpoint("qkv_writeback", a.device)
    if trace_first_candidate():
        starts = (0, 80, 4096, 8176)
        ac = torch.cat([a.detach()[s:s + 16].cpu() for s in starts]).double()
        observed = torch.cat([out.detach()[s:s + 16].cpu() for s in starts]).float()
        sc = torch.cat([sa.reshape(-1)[s:s + 16].detach().cpu() for s in starts])
        wc = w.detach().cpu().double()
        ws = sw.reshape(-1).detach().cpu()
        ref = ((ac @ wc.T).float() * sc[:, None] * ws[None, :]).to(torch.bfloat16).float()
        err = float((observed - ref).norm() / ref.norm())
        print("P800_LIVE_QKV_PROOF", err, "output_max", float(observed.abs().max()),
              "reference_max", float(ref.abs().max()), flush=True)
        assert err < 0.01, ("live QKV comparison", err)
    return True


def check(kind, reference, candidate):
    ref = reference.float()
    delta = torch.linalg.vector_norm(candidate.float() - ref)
    scale = torch.linalg.vector_norm(ref).clamp_min(1.0e-30)
    error = float(delta / scale)
    assert error == 0.0, (kind, error)
    assert torch.equal(reference.view(torch.int16), candidate.view(torch.int16)), kind
    _bit_exact[kind] = _bit_exact.get(kind, 0) + 1
    _checks[kind] = _checks.get(kind, 0) + 1
    _errors[kind] = max(_errors.get(kind, 0.0), error)
