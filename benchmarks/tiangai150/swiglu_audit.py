"""Observe actual Triton launches during capture and the first warmup request."""
import functools
import inspect
import json
import os
from pathlib import Path

import torch

_originals = []
_hits = {}
_request_rank = None


def watch(kernel):
    original = kernel.run
    name = f"{kernel.fn.__module__}.{kernel.fn.__name__}"
    file = inspect.getsourcefile(kernel.fn)

    @functools.wraps(original)
    def observed(x, *args, **kwargs):
        result = original(x, *args, **kwargs)
        shape = tuple(x.shape)
        capture = torch.cuda.is_current_stream_capturing()
        if capture and shape == (8, 768):
            phase = "decode_capture"
        elif _request_rank is not None and not capture and shape == (65536, 768):
            phase = "prefill_request"
        else:
            return result
        rank = torch.distributed.get_rank()
        _hits[rank, phase, name] = dict(rank=rank, phase=phase, kernel=name, source=file,
                                       shape=list(shape), dtype=str(x.dtype), device=x.device.index)
        return result

    kernel.run = observed
    _originals.append((kernel, original))


def install():
    from portable import swiglu as frozen
    if not Path(frozen.__file__).resolve().is_relative_to(Path("/work/portable")):
        raise RuntimeError(f"unexpected frozen package: {frozen.__file__}")
    watch(frozen._swiglu_int8)
    watch(frozen._swiglu_int8_width384)
    watch(frozen._swiglu_int8_width384_warp_rows)
    if os.environ["SWIGLU_ARM"] == "candidate":
        from lowbit_ops.backends.tiangai150 import swiglu as tiangai
        from lowbit_ops.ops.swiglu import gpu as kernels
        for module in (tiangai, kernels):
            if not Path(module.__file__).resolve().is_relative_to(Path("/candidate-site")):
                raise RuntimeError(f"unexpected candidate package: {module.__file__}")
        watch(tiangai._swiglu_int8_width384)
        watch(tiangai._swiglu_int8_width384_warp_rows)
        watch(kernels._swiglu_int8)


def begin(rank):
    global _request_rank
    _request_rank = rank


def finish(rank):
    if not _originals:
        return
    for kernel, original in _originals:
        kernel.run = original
    _originals.clear()
    records = list(_hits.values())
    arm = os.environ["SWIGLU_ARM"]
    expected = {
        "prefill_request": ("portable.swiglu" if arm == "frozen" else "lowbit_ops.backends.tiangai150.swiglu")
                           + "._swiglu_int8_width384_warp_rows",
        "decode_capture": ("portable.swiglu" if arm == "frozen" else "lowbit_ops.ops.swiglu.gpu")
                          + "._swiglu_int8",
    }
    path = Path(f"/reports/swiglu-rank{rank}.json")
    path.write_text(json.dumps(dict(arm=arm, rank=rank, actual=records), indent=2) + "\n")
    if {(r["rank"], r["phase"], r["kernel"]) for r in records} != {
            (rank, phase, name) for phase, name in expected.items()}:
        raise RuntimeError(f"SwiGLU dispatch mismatch; see {path}: {records}")
