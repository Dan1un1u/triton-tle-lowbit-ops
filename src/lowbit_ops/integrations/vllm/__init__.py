"""Bindings for workers whose expert block calls standalone SwiGLU."""

from functools import partial
import os

from ...ops.swiglu import swiglu_int8


def bind_swiglu(worker_module, *, implementation="auto"):
    """Bind a frozen worker's existing SwiGLU call site before graph capture.

    Call in the worker process after importing its adapter. Fused gate paths
    that bypass this symbol keep their original implementation.
    """
    if implementation not in ("auto", "portable", "specialized"):
        raise ValueError(f"Unknown SwiGLU implementation: {implementation!r}")
    if not callable(getattr(worker_module, "swiglu_int8", None)):
        raise ValueError(f"{worker_module.__name__} has no standalone swiglu_int8 call site")
    worker_module.swiglu_int8 = (
        swiglu_int8 if implementation == "auto"
        else partial(swiglu_int8, implementation=implementation)
    )


def register_tiangai150_swiglu():
    """Opt-in vLLM general plugin for the frozen BI-V150 Qwen3 worker."""
    enabled = os.environ.get("VLLM_PLUGINS", "").split(",")
    if "lowbit_ops_t150_swiglu" not in (name.strip() for name in enabled):
        return
    # The frozen model imports its worker by this top-level name. Importing a
    # second package-qualified copy would bind an inactive module instead.
    import vllm_t150_portable
    from qwen3_int8 import t150_moe

    bind_swiglu(vllm_t150_portable)
    bind_swiglu(t150_moe)
