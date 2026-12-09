"""Fuse the fixed Qwen3 Prefill RMSNorm and QKV without materializing unused BF16 activations."""

import torch
from functools import wraps

from lowbit_ops.integrations.vllm.hygon_bw1000 import bw1000_norm_rope_worker as attention_runtime

from lowbit_ops.integrations.vllm.hygon_bw1000 import bw1000_qkv_postcapture_worker as prepared

from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_profile_worker import ProfilingMixin
from lowbit_ops.ops.rmsnorm.kernels import _rmsnorm
from lowbit_ops.backends.hygon_bw1000.production.qkv_direct_norm_probe import _rmsnorm_direct_panel
from lowbit_ops.backends.hygon_bw1000.production.qkv_norm_tile_panels_probe import _tile_panel_gemm
from lowbit_ops.validation.reference import relative_l2
from lowbit_ops.backends.hygon_bw1000.production.residual_norm_layout_probe import reference


M, N, K, PANEL, TILE = 8192, 5120, 2048, 64, 256
FEATURE = "qkv_direct_norm_projection"
pipeline = prepared.pipeline
shared = prepared.shared


def verify_codes(x, residual, gain, codes, scale, updated):
    _, oracle_residual, oracle_codes, oracle_scale = reference(x, residual, gain, 1.0e-6)
    logical = prepared._logical_activations(codes)
    comparison_codes = torch.empty_like(codes)
    comparison_scale = torch.empty_like(scale)
    comparison_residual = torch.empty_like(updated)
    _rmsnorm[(M,)](x, residual, gain, comparison_codes, comparison_scale, comparison_residual, None,
                   K, 1.0e-6, True, True, False, num_warps=4, enable_fp_fusion=False)
    outputs = (logical, scale, updated)
    if not all(torch.equal(a, b) for a, b in zip(outputs, (comparison_codes, comparison_scale, comparison_residual), strict=True)):
        raise RuntimeError("Closing the QKV subgraph changed the residual, scale, or codes")
    residual_l2 = relative_l2(updated.cpu(), oracle_residual.cpu())
    restored_l2 = relative_l2((logical.float() * scale[:, None]).cpu(),
                              (oracle_codes.float() * oracle_scale[:, None]).cpu())
    if not all(0 <= err < .01 for err in (residual_l2, restored_l2)):
        raise RuntimeError(f"Closed subgraph RMSNorm L2 fails: {residual_l2} {restored_l2}")
    codes._bw1000_qkv_norm_check = dict(all_values_match_current=True, compared_codes=logical.numel(),
                                       residual_l2=residual_l2, restored_l2=restored_l2)


def can_fuse(layer, positions, x, residual):
    norm = layer.input_layernorm
    attention = layer.self_attn
    rotary = attention.rotary_emb
    qkv = attention.qkv_proj
    return (
        getattr(norm, "_bw1000_qkv_weight_ptr", None) == qkv.weight.data_ptr()
        and hasattr(qkv.weight, "_bw1000_qkv_packed_weight")
        and x.shape == (M,K) and x.dtype == torch.bfloat16 and x.is_contiguous()
        and residual is not None and residual.shape == x.shape and residual.dtype == x.dtype and residual.is_contiguous()
        and norm.variance_epsilon == 1.0e-6 and norm.weight.is_contiguous()
        and positions.numel() == M and positions.is_contiguous()
        and attention.dual_chunk_attention_config is None
        and (attention.num_heads, attention.num_kv_heads, attention.head_dim) == (32,4,128)
        and rotary.is_neox_style and rotary.rotary_dim == 128 and rotary.cos_sin_cache.dtype == x.dtype
        and rotary.cos_sin_cache.is_contiguous() and rotary.cos_sin_cache.shape[-1] == 128
        and M in attention_runtime._layouts
    )


def from_residual(layer, positions, x, residual):
    attention = layer.self_attn
    projection = attention.qkv_proj
    gain = layer.input_layernorm.weight
    weight = projection.weight
    packed = weight._bw1000_qkv_packed_weight
    weight_scale = projection._flagos_weight_scale
    normalized_codes = torch.empty((M,K), device=x.device, dtype=torch.int8)
    row_scale = torch.empty((M,), device=x.device, dtype=torch.float32)
    updated = torch.empty_like(x)
    _rmsnorm_direct_panel[(M,)](
        x, residual, gain, normalized_codes, row_scale, updated, None, M, K, PANEL, 1.0e-6,
        True, ".cs", 0, TILE, num_warps=4, enable_fp_fusion=False,
    )
    qkv = torch.empty((M,N), device=x.device, dtype=torch.bfloat16)
    _tile_panel_gemm[(M//TILE * (N//256),)](
        normalized_codes, packed, row_scale, weight_scale, qkv, M, N, K, TILE, 256, PANEL,
        4, 5, True, True, num_warps=8, num_stages=2, kpack=2, enable_fp_fusion=False,
    )
    shared._count("rmsnorm_int8", M)
    shared._count("qkv", M)
    pipeline._record_feature("projection")
    for feature in (*prepared.FEATURES, FEATURE):
        pipeline._record_feature(feature)
    if prepared.VALIDATING and layer.input_layernorm._bw1000_qkv_check_this:
        verify_codes(x, residual, gain, normalized_codes, row_scale, updated)
        prepared._verify_qkv(normalized_codes, weight, row_scale, weight_scale, qkv)

    q, k = attention_runtime.normalize_and_rotate_qk(
        qkv, attention.q_norm.weight, attention.k_norm.weight, positions.view(-1),
        attention.rotary_emb.cos_sin_cache,
        attention.q_norm.variance_epsilon, attention.k_norm.variance_epsilon,
        encode_query=False, **attention_runtime._layouts[M],
    )
    shared._count("rmsnorm_heads", M)
    shared._count("rmsnorm_heads", M)
    pipeline._record_feature("qk_norm_rope")
    v = qkv[:, attention.q_size + attention.kv_size:]
    out, _ = attention.o_proj(attention.attn(q, k, v))
    return out, updated


class Worker(prepared.Worker):
    def load_model(self, *args, **kwargs):
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer

        result = super().load_model(*args, **kwargs)
        baseline_forward = Qwen3MoeDecoderLayer.forward
        pipeline._FEATURE_COUNTS[FEATURE] = 47 * 4

        @wraps(baseline_forward)
        def closed_forward(layer, positions, hidden_states, residual):
            if not pipeline._prefill_feature(FEATURE) or not can_fuse(layer, positions, hidden_states, residual):
                return baseline_forward(layer, positions, hidden_states, residual)
            if not all(pipeline._prefill_feature(name) for name in ("projection", "qk_norm_rope", *prepared.FEATURES)):
                raise RuntimeError("Direct QKV requires the audited tiled Prefill and Q/K rotation paths")
            hidden_states, residual = from_residual(layer, positions, hidden_states, residual)
            hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
            return layer.mlp(hidden_states), residual

        Qwen3MoeDecoderLayer.forward = closed_forward
        return result


class ProfileAudit(ProfilingMixin, prepared.Audit):
    pass


Audit = prepared.Audit
