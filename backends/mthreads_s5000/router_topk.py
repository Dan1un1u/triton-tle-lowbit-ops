"""S5000 one-token, 128-expert Top-8 routing for Qwen3."""

import ctypes
from functools import cache, wraps
from pathlib import Path

import torch


@cache
def install(count):
    from vllm_musa.model_executor.layers.fused_moe.router import fused_topk_router

    library = ctypes.CDLL(str(Path(__file__).with_name("s5000_decode_router.so")))
    select = library.flagos_s5000_topk
    pointer = ctypes.c_void_p
    select.argtypes = [pointer, pointer, pointer, ctypes.c_int, pointer]
    select.restype = ctypes.c_int
    official = fused_topk_router._musa_jit_fused_topk

    @wraps(official)
    def fused_topk(
        hidden_states, gating_output, topk, renormalize, indices_type,
        correction_bias=None, scoring_func="softmax",
        shared_expert_gate_output=None, num_fused_shared_experts=0,
    ):
        if (hidden_states.shape == (1, 2048) and gating_output.shape == (1, 128)
                and gating_output.device.type == "musa" and hidden_states.device == gating_output.device
                and gating_output.dtype == torch.bfloat16 and gating_output.is_contiguous()
                and topk == 8 and renormalize and indices_type in (None, torch.int32, torch.int64)
                and scoring_func == "softmax" and correction_bias is None
                and shared_expert_gate_output is None and num_fused_shared_experts == 0):
            weights = torch.empty((1, 8), dtype=torch.float32, device=gating_output.device)
            ids = torch.empty((1, 8), dtype=torch.int32, device=gating_output.device)
            stream = torch.musa.current_stream(gating_output.device)
            handle = getattr(stream, "musa_stream", None)
            if handle is None:
                handle = stream.cuda_stream
            status = select(gating_output.data_ptr(), weights.data_ptr(), ids.data_ptr(), 0, handle)
            if status:
                raise RuntimeError(f"S5000 Top-8 returned MUSA status {status}")
            if indices_type is not None and ids.dtype != indices_type:
                ids = ids.to(indices_type)
            count("decode_router_topk", 1)
            return weights, ids
        return official(hidden_states, gating_output, topk, renormalize, indices_type,
                        correction_bias, scoring_func, shared_expert_gate_output,
                        num_fused_shared_experts)

    fused_topk_router._musa_jit_fused_topk = fused_topk

