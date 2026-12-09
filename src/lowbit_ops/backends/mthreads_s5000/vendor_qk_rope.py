"""Use the image's fused QK preparation at the Qwen3 MoE attention boundary."""
import os
from functools import cache, wraps

import torch

from lowbit_ops.backends.mthreads_s5000.native_qkv_writeback import WritebackInputs, pending


@cache
def install(count, mode):
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeAttention

    original = Qwen3MoeAttention.forward
    use_decode = mode in ("all", "decode")
    native_mode = os.environ.get("FLAGOS_S5000_QKV_WRITEBACK", "off")
    use_prefill = mode in ("all", "prefill")

    @wraps(original)
    def forward(layer, positions, hidden_states):
        rows = hidden_states.shape[0]
        rope = layer.rotary_emb
        use_fusion = (use_decode and rows == 1) or (use_prefill and rows == 8192)
        if not (use_fusion and hidden_states.device.type == "musa"
                and hidden_states.dtype == torch.bfloat16 and hidden_states.ndim == 2
                and (layer.head_dim, layer.q_size, layer.kv_size) == (128, 4096, 512)
                and positions.shape == (rows,) and positions.is_contiguous()
                and positions.device == hidden_states.device and positions.dtype == torch.int64
                and rope.is_neox_style and rope.rotary_dim == 128
                and rope.cos_sin_cache.device == hidden_states.device
                and rope.cos_sin_cache.dtype == hidden_states.dtype
                and layer.q_norm.variance_epsilon == layer.k_norm.variance_epsilon
                and layer.q_norm.weight.dtype == layer.k_norm.weight.dtype == hidden_states.dtype):
            return original(layer, positions, hidden_states)

        qkv, _ = layer.qkv_proj(hidden_states)
        q, k, v = qkv.split((4096, 512, 512), dim=-1)
        inputs = WritebackInputs(
            layer.attn, qkv, positions, rope.cos_sin_cache, layer.q_norm.weight,
            layer.k_norm.weight, layer.q_norm.variance_epsilon,
        )
        use_native = native_mode in ("all", "decode" if rows == 1 else "prefill")
        if use_native and getattr(layer.attn.impl.forward, "_flagos_qkv_writeback", False):
            token = pending.set(inputs)
            try:
                attn_out = layer.attn(q, k, v)
            finally:
                pending.reset(token)
        else:
            q, k = inputs.normalize(q, k)
            count("vendor_qk_norm_rope", rows)
            attn_out = layer.attn(q.reshape(rows, 4096), k.reshape(rows, 512), v)
        result, _ = layer.o_proj(attn_out)
        return result

    Qwen3MoeAttention.forward = forward
