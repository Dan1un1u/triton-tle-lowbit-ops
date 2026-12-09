"""Use validated BW1000 Q/K Norm and RoPE fusion with the packed K/V worker."""

from contextvars import ContextVar
from functools import wraps
import json
import math
import os
from pathlib import Path

import torch

from lowbit_ops.backends.hygon_bw1000.qk_norm_rope import normalize_and_rotate_qk
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_attention_wave_worker import pipeline
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_matrix_kv_worker import Audit as MatrixAudit, Worker as MatrixWorker
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_profile_worker import ProfilingMixin
from lowbit_ops.backends.hygon_bw1000.production.norm_rope_probe import reference_head


_decode_fusions = 0
_decode_checks = {}
_layouts = {}
_verify_prefill = False
_validation = []
_encode_decode_query = os.getenv("BW1000_FUSED_DECODE_QUERY") == "1"
_query_layout = dict(head_tile=16, num_warps=4, round_products=True)
_pending_query = ContextVar("bw1000_encoded_query", default=None)
_decode_query_calls = 0


def verify_decode_query(qkv, positions, attention, cache):
    source = qkv[-1:]
    position = positions[-1:].contiguous()
    options = (source, attention.q_norm.weight, attention.k_norm.weight, position, cache,
               attention.q_norm.variance_epsilon, attention.k_norm.variance_epsilon)
    _, _, encoded = normalize_and_rotate_qk(*options, encode_query=True, **_query_layout)
    original_q, _ = normalize_and_rotate_qk(*options, **_layouts[1])
    original = pipeline.shared.quantize_token_heads(original_q.view(1, 32, 128))

    cos, sin = cache.index_select(0, position.long()).float().unsqueeze(1).chunk(2, dim=-1)
    expected_q = reference_head(source[:, :4096].view(1, 32, 128), attention.q_norm.weight,
                                attention.q_norm.variance_epsilon, cos, sin, True).view(1, 32, 128).float()
    peak = expected_q.abs().amax(dim=-1)
    scale = torch.where(peak > 0.0, peak * (1.0 / 127.0), 1.0)
    code = (expected_q / scale[..., None]).round().clamp(-127, 127).to(torch.int8)
    expected = code.float() * scale[..., None]
    actual = encoded.codes.float() * encoded.scales[..., None]
    norm = expected.norm().item()
    relative_l2 = (actual - expected).norm().item() / (norm if norm else 1.0)
    if not math.isfinite(relative_l2) or relative_l2 >= 0.01:
        raise RuntimeError(f"Fused Decode query encoding relative L2 is {relative_l2}")
    return {"relative_l2": relative_l2, "elements": expected.numel(),
            "codes_match_control": torch.equal(encoded.codes, original.codes),
            "scales_match_control": torch.equal(encoded.scales, original.scales)}


def verify_qk(attention, qkv, positions, q, k, cache):
    # This runs on a separate validation request, after the hot samples.
    errors = {}
    for key, offset, heads, norm, output in (
        ("q", 0, 32, attention.q_norm, q),
        ("k", 4096, 4, attention.k_norm, k),
    ):
        source = qkv[:, offset:offset + heads * 128].view(-1, heads, 128)
        squared_error, squared_norm = 0.0, 0.0
        for x, shifts, actual in zip(source.split(256), positions.split(256), output.split(256), strict=True):
            cos, sin = cache.index_select(0, shifts.long()).float().unsqueeze(1).chunk(2, dim=-1)
            expected = reference_head(x, norm.weight, norm.variance_epsilon, cos, sin, True).float()
            squared_error += (actual.float() - expected).square().sum().item()
            squared_norm += expected.square().sum().item()
        relative_l2 = math.sqrt(squared_error / squared_norm) if squared_norm else math.sqrt(squared_error)
        if not math.isfinite(relative_l2) or relative_l2 >= 0.01:
            raise RuntimeError(f"BW1000 Q/K Norm and RoPE real-input check failed for {key}: {relative_l2}")
        errors[key] = {"relative_l2": relative_l2, "elements": output.numel()}
    result = {"last_position": positions[-1].item(), "outputs": errors}
    if _encode_decode_query:
        result["decode_query"] = verify_decode_query(qkv, positions, attention, cache)
    _validation.append(result)


class Worker(MatrixWorker):
    def load_model(self, *args, **kwargs):
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeAttention

        global _layouts, _decode_fusions, _decode_checks, _decode_query_calls
        plan = json.loads(Path("/work/picked-norm-rope-graph.json").read_text())
        _layouts = {int(rows): layout for rows, layout in plan.items()}
        if not _layouts or not _layouts.keys() <= {1, 8192}:
            raise ValueError("BW1000 Q/K Norm and RoPE plan must specify validated Qwen3 shapes")
        _decode_fusions = 0
        _decode_checks = {}
        _decode_query_calls = 0
        if 8192 in _layouts:
            pipeline._FEATURE_COUNTS["qk_norm_rope"] = 192
        original = Qwen3MoeAttention.forward

        @wraps(original)
        def forward(attention, positions, hidden_states):
            global _decode_fusions
            rows = hidden_states.shape[0]
            rotary = attention.rotary_emb
            supports_layout = rows in _layouts and (rows == 1 or pipeline._prefill_feature("qk_norm_rope"))
            if not supports_layout:
                return original(attention, positions, hidden_states)
            cache = rotary.cos_sin_cache
            checks = {
                "hidden": hidden_states.ndim == 2 and hidden_states.dtype == torch.bfloat16,
                "positions": positions.numel() == rows and positions.is_contiguous(),
                "chunk_attention": attention.dual_chunk_attention_config is None,
                "geometry": (attention.num_heads, attention.num_kv_heads, attention.head_dim) == (32, 4, 128),
                "rotary": rotary.is_neox_style and rotary.rotary_dim == 128,
                "cache": cache.dtype == hidden_states.dtype and cache.is_contiguous() and cache.shape[-1] == 128,
            }
            capturing = rows == 1 and pipeline.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing()
            if capturing and not _decode_checks:
                _decode_checks.update(checks, rotary_type=type(rotary).__name__, position_shape=tuple(positions.shape),
                                      rotary_dispatch=getattr(rotary._forward_method, "__qualname__", None))
            if not all(checks.values()):
                return original(attention, positions, hidden_states)
            positions = positions.view(-1)
            qkv, _ = attention.qkv_proj(hidden_states)
            fuse_query = _encode_decode_query and rows == 1
            layout = _query_layout if fuse_query else _layouts[rows]
            qk = normalize_and_rotate_qk(
                qkv, attention.q_norm.weight, attention.k_norm.weight, positions, cache,
                attention.q_norm.variance_epsilon, attention.k_norm.variance_epsilon,
                encode_query=fuse_query, **layout,
            )
            q, k = qk[:2]
            if _verify_prefill and rows == 8192 and attention.attn.layer_name.endswith("layers.47.self_attn.attn"):
                verify_qk(attention, qkv, positions, q, k, cache)
            # Retain the two logical normalization calls in the existing audit.
            pipeline.shared._count("rmsnorm_heads", rows)
            pipeline.shared._count("rmsnorm_heads", rows)
            if rows > 1:
                pipeline._record_feature("qk_norm_rope")
            elif capturing:
                _decode_fusions += 1
            value = qkv[:, attention.q_size + attention.kv_size:]
            if fuse_query:
                scope = _pending_query.set((q, qk[2]))
                try:
                    attn_output = attention.attn(q, k, value)
                finally:
                    _pending_query.reset(scope)
            else:
                attn_output = attention.attn(q, k, value)
            result, _ = attention.o_proj(attn_output)
            return result

        Qwen3MoeAttention.forward = forward
        loaded = super().load_model(*args, **kwargs)
        if _encode_decode_query:
            original_query = pipeline.shared.quantize_token_heads

            @wraps(original_query)
            def consume_query(source, bits=8):
                global _decode_query_calls
                pending = _pending_query.get()
                if (pending is None or bits != 8 or source.shape != (1, 32, 128)
                        or source.data_ptr() != pending[0].data_ptr()):
                    return original_query(source, bits=bits)
                _pending_query.set(None)
                if pipeline.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
                    _decode_query_calls += 1
                return pending[1]

            pipeline.shared.quantize_token_heads = consume_query
        return loaded


class Audit(MatrixAudit):
    def portable_capture(self):
        result = super().portable_capture()
        expected = result["matrix_key_decode"] if 1 in _layouts else 0
        if _decode_fusions != expected:
            raise RuntimeError(
                f"Expected {expected} fused Q/K Norm and RoPE capture calls, got {_decode_fusions}. "
                f"Capture conditions were {_decode_checks}"
            )
        if _encode_decode_query and _decode_query_calls != expected:
            raise RuntimeError(f"Expected {expected} fused Decode query encodes, got {_decode_query_calls}")
        return dict(result, qk_norm_rope=_decode_fusions, qk_norm_rope_conditions=_decode_checks,
                    fused_decode_query=_decode_query_calls)

    def begin_qk_norm_validation(self):
        global _verify_prefill
        _validation.clear()
        _verify_prefill = True
        return True

    def finish_qk_norm_validation(self):
        global _verify_prefill
        _verify_prefill = False
        if [record["last_position"] for record in _validation] != [8191, 16383, 24575, 32767]:
            raise RuntimeError("BW1000 Q/K Norm and RoPE validation did not see four actual Prefill chunks")
        return _validation.copy()


class ProfileAudit(ProfilingMixin, Audit):
    pass
