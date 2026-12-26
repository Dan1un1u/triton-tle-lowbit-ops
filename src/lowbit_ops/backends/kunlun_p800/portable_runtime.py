"""Connect the shared W8A8 kernels to xvLLM's single-P800 Qwen3 graph."""

from collections import Counter
from functools import cache, wraps
import os

import torch
from vllm_xpu.v1.worker.xpu_worker import XPUWorker

from portable.rmsnorm import rmsnorm_bf16, rmsnorm_heads_bf16
from portable.swiglu import swiglu_int8
from quant_attention.attention import low_bit_paged_attention
from quant_attention.cache import quantize_qkv_to_paged, view_reserved_kv_page
from quant_attention.kunlun_attention import paged_attention
from quant_attention.tensors import quantize_rows
from qwen3_int8.int8_gemm import (
    expert_row_tiles,
    grouped_int8_gemm,
    indexed_expert_int8_gemm,
    scaled_int8_gemm,
)
from qwen3_int8.kunlun_gemm import _use_native_int8

from .decode_attention_o_quant import take_decode_o_activation
from .decode_route_combine import try_decode_route_combine
from .packed_moe import grouped_moe_padded, try_grouped_moe_mixed
from .raw_prefill import (
    expand_prefill_kv_values, gather_prefill_kv_scales, try_decode_head_rmsnorm, try_prefill_head_rmsnorm, try_prefill_query,
    try_prefill_query_pack, try_rmsnorm_int8,
)
from .prefill_rmsnorm_stages import try_prefill_boundary_norm
from .projection_quant import try_encode_decode_o_activation, try_encode_prefill_o_activation


_norm_outputs = {}
_captured = Counter()
_prefill = Counter()
_initializing = True
_audit_prefill = False
_audited = False
_prefill_route_sort_mode = "stock"
_prefill_route_sort_calls = Counter()


def set_prefill_route_sort_mode(mode):
    global _prefill_route_sort_mode
    if mode not in {"stock", "int8", "verify"}:
        raise ValueError(f"Unknown Prefill route sorting mode {mode}")
    _prefill_route_sort_mode = mode
    _prefill_route_sort_calls.clear()


def read_prefill_route_sort_calls():
    return dict(_prefill_route_sort_calls)


def _sort_prefill_routes(ids, use_packed_moe):
    if _prefill_route_sort_mode == "stock" or not use_packed_moe:
        if use_packed_moe:
            _prefill_route_sort_calls["stock"] += 1
        return torch.sort(ids)
    # The single-device router emits expert indices in [0, 127] for this
    # exact 128-expert projection. Int8 retains every key and its ordering.
    if _prefill_route_sort_mode == "verify":
        assert int(ids.min()) >= 0 and int(ids.max()) < 128
        reference = torch.sort(ids)
    values, order = torch.sort(ids.to(torch.int8))
    result = values.int(), order
    if _prefill_route_sort_mode == "verify":
        assert all(torch.equal(a, b) for a, b in zip(reference, result, strict=True))
        _prefill_route_sort_calls["verified"] += 1
    _prefill_route_sort_calls["int8"] += 1
    return result


_per_layer = ("qkv", "o_proj", "gate_up", "down", "swiglu", "attention_softmax", "kv_write")


def _packed_moe_enabled():
    return os.environ.get("FLAGOS_P800_PACKED_MOE_PREFILL") == "1" and _use_native_int8()


def _native_prefill_qk_norm_enabled():
    return os.environ.get("FLAGOS_P800_PREFILL_NATIVE_QK_NORM") == "1"


def _count(name, rows):
    if _audit_prefill and rows > 1:
        _prefill[name] += 1
    elif _initializing and torch.cuda.is_current_stream_capturing():
        _captured[name] += 1


def capture_dispatch():
    global _initializing
    _initializing = False
    if _norm_outputs:
        raise RuntimeError("A captured RMSNorm output did not reach its consumer")
    head_norm = "decode_qk_norm_rope" if _captured["decode_qk_norm_rope"] else "rmsnorm_heads"
    if any(_captured[key] < 48 for key in (*_per_layer, "rmsnorm_int8", head_norm)):
        raise RuntimeError(f"Missing shared kernels in the Decode graph: {_captured}")
    return dict(_captured)


def begin_request():
    global _audit_prefill
    _prefill.clear()
    _audit_prefill = True


def finish_request():
    global _audit_prefill, _audited
    if not _audit_prefill:
        return None
    _audit_prefill = False
    _audited = True
    expected = {key: 48 * 4 for key in _per_layer}
    expected["rmsnorm_int8"] = 2 * 48 * 4
    expected["prefill_native_int8_qk"] = 48 * 4
    qk_norm = "native_qk_norm" if _native_prefill_qk_norm_enabled() else "rmsnorm_heads"
    expected[qk_norm] = 2 * 48 * 4
    if _packed_moe_enabled():
        expected["packed_moe"] = 48 * 4
    if _norm_outputs or any(_prefill[key] != count for key, count in expected.items()):
        raise RuntimeError(f"Missing shared kernels in the four Prefill chunks: {_prefill}")
    return dict(_prefill)


def _take_codes(value):
    result = _norm_outputs.pop(value.data_ptr(), None)
    if result is None:
        raise RuntimeError("Projection needs INT8 codes from the shared RMSNorm")
    return result


def _norm(self, value, residual=None):
    if self.variance_size_override is not None:
        raise ValueError("The shared Qwen3 RMSNorm uses the full width")
    quantize = getattr(self, "_flagos_quantize", False)
    if (not quantize and residual is None and value.ndim == 3 and value.shape[0] == 1
            and os.environ.get("FLAGOS_P800_DECODE_HEAD_NORM") == "1"):
        decoded = try_decode_head_rmsnorm(value, self.weight, self.variance_epsilon)
        if decoded is not None:
            _count("rmsnorm_heads", 1)
            _count("decode_head_rmsnorm_raw", 1)
            return decoded
    if (not quantize and residual is None and value.ndim == 3 and value.shape[-1] == 128
            and value.stride(-1) == 1 and value.shape[0] >= 128):
        if (value.shape[0] == 8192 and value.shape[1] in (4, 32)
                and value.dtype == torch.bfloat16 and _native_prefill_qk_norm_enabled()):
            heads = value.contiguous().view(-1, 128)
            normalized = torch.empty_like(heads)
            torch.ops._C.rms_norm(normalized, heads, self.weight, self.variance_epsilon)
            _count("native_qk_norm", value.shape[0])
            return normalized.view_as(value)
        out = None
        if os.environ.get("FLAGOS_P800_PREFILL_VECTOR_HEAD_NORM") == "1":
            out = try_prefill_head_rmsnorm(value, self.weight, self.variance_epsilon)
        if out is None:
            out = rmsnorm_heads_bf16(value, self.weight, self.variance_epsilon, row_tile=256)
        else:
            _count("prefill_head_norm_raw", value.shape[0])
            if os.environ.get("FLAGOS_P800_PREFILL_HEAD_NORM_PIPELINE") == "1":
                _count("prefill_head_norm_pipeline", value.shape[0])
        next_residual = encoded = None
    else:
        result = try_rmsnorm_int8(value, residual, self.weight, self.variance_epsilon) if quantize else None
        if result is None:
            result = try_prefill_boundary_norm(
                value, residual, self.weight, self.variance_epsilon, quantize=quantize
            )
        if result is None:
            result = rmsnorm_bf16(
                value, self.weight, self.variance_epsilon, residual=residual, quantize=quantize
            )
        out, next_residual, encoded = result
    if encoded is not None:
        _norm_outputs[out.data_ptr()] = encoded
    name = "rmsnorm_int8" if quantize else "rmsnorm_heads" if value.shape[-1] == 128 else "rmsnorm_final"
    _count(name, value.shape[0])
    return out if residual is None else (out, next_residual)


def _dense(self, layer, value, bias=None):
    if bias is not None or not self.config.is_channelwise or self.config.is_static_input_scheme:
        raise ValueError("The shared projection requires symmetric per-token W8A8 without bias")
    if layer.prefix.endswith(".qkv_proj"):
        codes, scales = _take_codes(value)
        name = "qkv"
    elif layer.prefix.endswith(".o_proj"):
        rows = value.reshape(-1, value.shape[-1])
        encoded = take_decode_o_activation(rows)
        if encoded is not None:
            _count("decode_o_activation_fused_merge", rows.shape[0])
        else:
            encoded = try_encode_decode_o_activation(rows)
        if encoded is not None:
            _count("decode_o_activation_packed", rows.shape[0])
        else:
            encoded = try_encode_prefill_o_activation(rows)
            if encoded is not None:
                _count("prefill_o_activation_vector", rows.shape[0])
        if encoded is None:
            encoded = quantize_rows(rows)
        codes, scales = encoded.codes, encoded.scales
        name = "o_proj"
    else:
        raise ValueError(f"Unexpected INT8 projection {layer.prefix}")
    result = scaled_int8_gemm(
        codes, layer.weight, scales, layer._flagos_weight_scale, output_dtype=value.dtype
    )
    _count(name, codes.shape[0])
    return result.view(*value.shape[:-1], layer.weight.shape[0])


def _moe(self, layer, x, topk_weights, topk_ids, shared_experts_input=None):
    value = x
    if layer.apply_router_weight_on_input or layer.expert_map is not None:
        raise ValueError("The shared Qwen3 MoE adapter requires local experts on one device")
    codes, scales = _take_codes(value)
    rows, routes_per_token = topk_ids.shape
    ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
    combine_in_packed = False
    if rows == 1:
        gate_up = indexed_expert_int8_gemm(
            codes, layer.w13_weight, scales, layer._flagos_gate_scale, ids,
            output_dtype=value.dtype,
        )
        down_codes, down_scales = swiglu_int8(gate_up)
        down = indexed_expert_int8_gemm(
            down_codes, layer.w2_weight, down_scales, layer._flagos_down_scale, ids,
            output_dtype=value.dtype,
        )
    else:
        use_packed_moe = (
            (rows, routes_per_token) == (8192, 8) and value.dtype == torch.bfloat16
            and layer.w13_weight.shape == (128, 1536, 2048)
            and layer.w2_weight.shape == (128, 2048, 768) and _packed_moe_enabled()
        )
        sorted_ids, order = _sort_prefill_routes(ids, use_packed_moe)

        def count_routes():
            ends = torch.searchsorted(sorted_ids, layer._flagos_expert_bounds)
            return (ends[1:] - ends[:-1]).to(torch.int32)

        large_tile = use_packed_moe and os.environ.get("FLAGOS_P800_PACKED_MOE_M128") == "1"
        block_m = 128 if large_tile else 32
        from .packed_moe import use_sorted_route_extents

        sizes = None if large_tile and use_sorted_route_extents() else count_routes()
        if use_packed_moe:
            combine_in_packed = os.environ.get("FLAGOS_P800_PREFILL_FUSED_MOE_COMBINE") == "1"
            combine_weights = topk_weights if combine_in_packed else None
            down = try_grouped_moe_mixed(
                codes, scales, layer.w13_weight, layer._flagos_gate_scale,
                layer.w2_weight, layer._flagos_down_scale, sizes, value.dtype,
                order=order, block_m=block_m, combine_weights=combine_weights,
                sorted_ids=sorted_ids,
            )
            if down is None:
                if sizes is None:
                    sizes = count_routes()
                token = torch.div(order, routes_per_token, rounding_mode="floor")
                offsets = expert_row_tiles(sizes, block_m=block_m)
                down = grouped_moe_padded(
                    codes, scales, layer.w13_weight, layer._flagos_gate_scale,
                    layer.w2_weight, layer._flagos_down_scale, offsets, value.dtype,
                    routed_tokens=token, order=order, block_m=block_m, combine_weights=combine_weights,
                )
            _count("packed_moe", rows)
            if large_tile:
                _count("packed_moe_async", rows)
        else:
            token = torch.div(order, routes_per_token, rounding_mode="floor")
            offsets = expert_row_tiles(sizes, block_m=block_m)
            sorted_codes = codes.index_select(0, token)
            sorted_scales = scales.index_select(0, token)
            gate_up = grouped_int8_gemm(
                sorted_codes, layer.w13_weight, sorted_scales, layer._flagos_gate_scale, offsets,
                output_dtype=value.dtype, num_stages=1,
            )
            down_codes, down_scales = swiglu_int8(gate_up)
            sorted_down = grouped_int8_gemm(
                down_codes, layer.w2_weight, down_scales, layer._flagos_down_scale, offsets,
                output_dtype=value.dtype, num_stages=1,
            )
            down = torch.empty_like(sorted_down).index_copy_(0, order, sorted_down)
    for name in ("gate_up", "swiglu", "down"):
        _count(name, rows)
    if combine_in_packed:
        return down
    if rows == 1:
        combined = try_decode_route_combine(down, topk_weights)
        if combined is not None:
            _count("decode_fused_route_combine", rows)
            return combined
    routed = down.view(rows, routes_per_token, -1).float() * topk_weights.float().unsqueeze(-1)
    return routed.sum(dim=1).to(value.dtype)


def _cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"):
    return 2, num_blocks, block_size, num_kv_heads, head_size


_PREFILL_SKIP_WINDOW_GUARD = False
_PREFILL_MERGE_ROWS = 0
_PREFILL_FRINGE_CONTEXTS = frozenset()
_PREFILL_HISTORY_EARLY_VALUE = False
_PREFILL_NATIVE_HISTORY = False
_PREFILL_CALIBRATED_ANCHOR = False
_PREFILL_ANCHOR_BOUNDS = False
_PREFILL_SPLIT_P_PACK = False
_PREFILL_VECTOR_SCALE = False
_PREFILL_COHORT = False
_PREFILL_GROUPED_LAUNCH = False
_PREFILL_KEY384 = False
_PREFILL_SHORT_COHORT = frozenset()
_PREFILL_BATCHED_WINDOWS = False
_PREFILL_COMPACT_CONTEXTS = frozenset()
_PREFILL_COMPACT_CAPTURE = frozenset()
_PREFILL_COMPACT_CAPTURE_INDEX = 0
_PREFILL_ATTENTION_TIMING = None
_PREFILL_GROUPED_RANGE = False
_PREFILL_SCALE_GUARD_MODE = 0
_PREFILL_V_GAIN_CONTEXTS = ()
_PREFILL_DIRECT_PAGED_V_CONTEXTS = ()
_PREFILL_REUSE_PAGE_IDS = False
_PREFILL_VECTOR_QPACK_CONTEXTS = ()
_PREFILL_TOKEN_Q_CONTEXTS = ()
_PREFILL_RESIDENT_K_MODE = "stock"


def set_prefill_resident_k_mode(mode):
    global _PREFILL_RESIDENT_K_MODE
    if mode not in {"stock", "resident", "verify", "fused", "verify_fused"}:
        raise ValueError(mode)
    _PREFILL_RESIDENT_K_MODE = mode



def _grouped_range_decisions(qsteps, ksteps, vsteps, certify_v_gain=False):
    finite_scales = torch.isfinite(qsteps).all() & torch.isfinite(ksteps).all()
    q_peak = qsteps.abs().amax()
    k_peak = ksteps.abs().amax()
    v_peak = vsteps.abs().amax()
    decisions = (
        finite_scales,
        v_peak <= 512.0,
        (q_peak <= 1024.0) & (k_peak <= 65536.0) & (q_peak * k_peak <= 0.25),
        (q_peak <= 65504.0 / 160000.0) & (k_peak <= 65504.0),
    )
    if certify_v_gain:
        # 128 is the largest possible magnitude for any signed INT8 code.
        # 4080 survives both BF16 and FP16 rounding below the 4094 limit.
        decisions += ((v_peak <= 31.875) & torch.isfinite(vsteps).all(),)
    return torch.stack(decisions).tolist()


def _prefill_page_ids(metadata, keys, capacity):
    block_tables = metadata.block_tables
    seq_lens = metadata.seq_lens_tensor
    checked = None
    if _PREFILL_REUSE_PAGE_IDS:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context, is_forward_context_available

        context = get_forward_context() if is_forward_context_available() else None
        if context is not None and context.cudagraph_runtime_mode == CUDAGraphMode.NONE and context.ubatch_slices is None:
            # xvLLM builds the mapping before each forward. It remains read-only
            # across the attention layers and can be overwritten at the next step.
            checked = context.additional_kwargs.setdefault("flagos_p800_checked_page_ids", {})
            blocks_version = None if torch.is_inference(block_tables) else block_tables._version
            lens_version = None if torch.is_inference(seq_lens) else seq_lens._version
            key = (id(block_tables), blocks_version, id(seq_lens), lens_version, keys, capacity)
            cached = checked.get(key)
            if cached is not None:
                return cached[2], True

    page_ids = block_tables[0, :keys // 128].to(torch.long)
    if not bool(((page_ids >= 0) & (page_ids < capacity)).all() & (seq_lens[0] == keys)):
        raise ValueError("Prefill graph probe requires all active KV pages to be mapped")
    if checked is not None:
        checked[key] = (block_tables, seq_lens, page_ids)
    return page_ids, False


def _native_prefill(encoded, k_pages, v_pages, metadata, scale, target, *, layer_name=None):
    global _PREFILL_COMPACT_CAPTURE_INDEX

    from band import build as build_banded
    from sparse_stable import build as build_sparse
    from stable_segments import build as build_stable

    n = encoded.codes.shape[0]
    keys = metadata.max_kv_len
    if (n != 8192 or metadata.max_query_len != n
            or keys not in (8192, 16384, 24576, 32768)
            or metadata.block_tables.shape[0] != 1 or k_pages.codes.shape[1:] != (128, 4, 128)):
        raise ValueError(f"Native P800 Prefill graph probe needs one 8K query chunk, got {n=} {keys=}")
    from . import prefill_projection_runtime

    checkpoint = prefill_projection_runtime.checkpoint
    page_ids, reused_pages = _prefill_page_ids(metadata, keys, k_pages.codes.shape[0])
    checkpoint("page_ids", encoded.codes.device)
    flag = "reuse" if reused_pages else "check"
    _count(f"prefill_page_ids_{flag}_{keys}", n)
    keep_token_q = keys in _PREFILL_TOKEN_Q_CONTEXTS and encoded.codes.is_contiguous()
    q = encoded.codes.transpose(0, 1)
    if not keep_token_q:
        q = q.contiguous()
    qsteps = prefill_projection_runtime.pack_query_scale(encoded.scales, scale)
    native_scale_dma = (os.environ.get("FLAGOS_P800_PREFILL_SCALE_DMA") == "1"
                        and k_pages.page_scale_head_major and v_pages.page_scale_head_major)
    native_page_values = native_scale_dma and os.environ.get("FLAGOS_P800_PREFILL_PAGE_VALUES") == "1"
    prepare_pv_pages = (native_page_values and keys in _PREFILL_DIRECT_PAGED_V_CONTEXTS
                        and keys in _PREFILL_V_GAIN_CONTEXTS)
    k = None
    fused_kv_pages = False
    if _PREFILL_RESIDENT_K_MODE != "stock" and keys in (24576, 32768):
        from compact_full import RESIDENT_WORKSPACE_CONTEXTS, key_tile, _resident_workspace
        from threading import get_ident

        tile = key_tile(keys)
        if keys % tile == 0 and (keys - n) % tile == 0 and keys in RESIDENT_WORKSPACE_CONTEXTS:
            stream = torch.cuda.current_stream(q.device).cuda_stream
            k, _, _, _, _ = _resident_workspace(q.device, keys, keys - n, keys, stream, get_ident())
            fused_kv_pages = (prepare_pv_pages and tile == 512
                              and _PREFILL_RESIDENT_K_MODE in ("fused", "verify_fused")
                              and k_pages.codes.stride()[1:] == v_pages.codes.stride()[1:] == (512, 128, 1))
            if not fused_kv_pages:
                gathered_k = k_pages.codes.index_select(0, page_ids).reshape(keys, 4, 128).transpose(0, 1)
                k.copy_(gathered_k)
                if _PREFILL_RESIDENT_K_MODE == "verify":
                    assert torch.equal(k, gathered_k.contiguous())
                    _count(f"prefill_resident_k_checked_{keys}", n)
            _count(f"prefill_k_direct_resident_{keys}", n)
    from pv_features import JOIN_SHORT
    short_join = (JOIN_SHORT and prepare_pv_pages and keys in (8192, 16384)
                  and k_pages.codes.stride()[1:] == v_pages.codes.stride()[1:] == (512, 128, 1))
    if short_join:
        k = torch.empty((4, keys, 128), dtype=torch.int8, device=q.device)
    elif k is None:
        k = k_pages.codes.index_select(0, page_ids).reshape(keys, 4, 128).transpose(0, 1).contiguous()
    checkpoint("k_codes", q.device)
    prepared_pv = None
    if native_page_values:
        if prepare_pv_pages:
            from expand_paged_pv import expand_paged_pv, resident_paged_pv

            prepared_pv = resident_paged_pv(q.device,keys)
            if fused_kv_pages or short_join:
                from expand_paged_kv import expand_paged_kv

                ksteps, vsteps, values = expand_paged_kv(k_pages, v_pages, page_ids, *prepared_pv, k)
                _count(f"prefill_fused_kv_pages_{keys}", n)
                if _PREFILL_RESIDENT_K_MODE == "verify_fused":
                    source = k_pages.codes.index_select(0, page_ids).reshape(keys, 4, 128)
                    assert torch.equal(k, source.transpose(0, 1)), keys
                    _count(f"prefill_fused_kv_checked_{keys}", n)
            else:
                ksteps, vsteps, values = expand_paged_pv(k_pages, v_pages, page_ids, *prepared_pv)
        else:
            ksteps, vsteps, values = expand_prefill_kv_values(k_pages, v_pages, page_ids)
        _count("prefill_native_page_values", n)
    else:
        ksteps, vsteps = gather_prefill_kv_scales(k_pages, v_pages, page_ids, native=native_scale_dma)
        v = v_pages.codes.index_select(0, page_ids).float()
        values = (v * vsteps[..., None]).bfloat16().reshape(keys, 4, 128).transpose(0, 1).contiguous()
    checkpoint("kv_values_ready", q.device)
    if prefill_projection_runtime.trace_first_candidate():
        scale_groups = (qsteps.detach().cpu(), ksteps.detach().cpu(), vsteps.detach().cpu())
        print("P800_QSCALE_LIVE_RANGE", keys,
              [(float(x.abs().max()), int((~x.isfinite()).sum())) for x in scale_groups],
              flush=True)
    if native_scale_dma:
        _count("prefill_native_scale_dma", n)
    if q.dtype != torch.int8 or k.dtype != torch.int8 or target.dtype != torch.bfloat16:
        raise TypeError("Native INT8 QK and BF16 output are required")
    # Keep reductions and products in FP32 and transfer the four decisions together.
    certified_v_gain = False
    prefix = None
    if _PREFILL_GROUPED_RANGE:
        verify_v_gain = keys in _PREFILL_V_GAIN_CONTEXTS
        decisions = None
        if _PREFILL_SCALE_GUARD_MODE:
            from .prefill_scale_guard import try_scale_guard, prefix_workspace

            prefix = prefix_workspace(vsteps, values) if fused_kv_pages else None
            decisions = try_scale_guard(qsteps, ksteps, vsteps, verify_v_gain,values=values,prefix=prefix)
            if decisions is None:
                prefix = None
            elif prefix is not None:
                _count(f"prefill_prefix_gain_{keys}",n)
            if decisions is not None:
                _count(f"prefill_fused_scale_guard_{keys}", n)
                if _PREFILL_SCALE_GUARD_MODE == 2:
                    expected = _grouped_range_decisions(qsteps, ksteps, vsteps, verify_v_gain)
                    if decisions != expected:
                        raise RuntimeError(f"P800 scale guard mismatch at {keys} KV: {decisions} versus {expected}")
                    _count(f"prefill_checked_scale_guard_{keys}", n)
        if decisions is None:
            decisions = _grouped_range_decisions(qsteps, ksteps, vsteps, verify_v_gain)
        finite, safe_values, native_range, compact_bounds = decisions[:4]
        if prefill_projection_runtime.trace_first_candidate():
            print("P800_QSCALE_LIVE_GUARD", keys, decisions, flush=True)
            if keys in _PREFILL_COMPACT_CONTEXTS:
                assert finite and safe_values and native_range and compact_bounds, decisions
        certified_v_gain = verify_v_gain and decisions[4]
        if not finite:
            raise ValueError("Prefill requires finite INT8 scales")
        _count(f"prefill_grouped_range_{keys}", n)
    else:
        finite_scales = torch.isfinite(qsteps).all() & torch.isfinite(ksteps).all()
        if not bool(finite_scales):
            raise ValueError("Prefill requires finite INT8 scales")
        safe_values = bool(vsteps.abs().amax() <= 512.0)
        if safe_values:
            q_peak, k_peak = qsteps.abs().amax(), ksteps.abs().amax()
            native_range = bool((q_peak <= 1024.0) & (k_peak <= 65536.0)
                                & (q_peak * k_peak <= 0.25))
            compact_bounds = native_range and bool((q_peak <= 65504.0 / 160000.0) & (k_peak <= 65504.0))
    query_window = 512
    if safe_values:
        if keys in _PREFILL_COMPACT_CONTEXTS:
            compact_range = native_range and compact_bounds
            if compact_range:
                from compact_full import HISTORY_P_EXTRA, RESIDENT_WORKSPACE_CONTEXTS, SAMPLE_MASS_COMPENSATION, SHORT_LONG_FIRST, SHORT_P_SHIFT, USE_DENSE_DENOMINATOR
                from compact_live import BANK_ANCHOR_CONTEXTS, OVERLAP_WRITEBACK_CONTEXTS, RELATIVE_MASK_CONTEXTS, STRIDED_REPAIR_CONTEXTS, USE_SPLIT_WRITEBACK, run_tail
                from cohort_plan_position64 import PEAK_ONLY_SAMPLE_BY_CONTEXT, USE_VISIBLE_PREFIX, compact_sample_count

                capture = None
                if _PREFILL_COMPACT_CAPTURE:
                    index = _PREFILL_COMPACT_CAPTURE_INDEX
                    _PREFILL_COMPACT_CAPTURE_INDEX += 1
                    if index in _PREFILL_COMPACT_CAPTURE:
                        capture = index
                active_pv = prepared_pv if certified_v_gain else None
                from pv_features import recent_layer
                refine_peak = recent_layer(layer_name,keys)
                if refine_peak:
                    _count(f"prefill_refined_peak_{keys}",n)
                flags, plan = run_tail(q,k,values,qsteps,ksteps,target,capture_index=capture,
                                       certified_v_gain=certified_v_gain,prepared_pv=active_pv,refine_peak=refine_peak,layer=layer_name,prefix=prefix)
                if active_pv is not None:
                    _count(f"prefill_direct_paged_v_{keys}",n)
                if certified_v_gain:
                    _count(f"prefill_certified_v_gain_{keys}", n)
                _count(f"prefill_compact_tail_{keys}", n)
                if keep_token_q:
                    _count(f"prefill_token_major_q_{keys}", n)
                if keys in BANK_ANCHOR_CONTEXTS:
                    _count(f"prefill_bank_anchor_{keys}", n)
                if keys in RESIDENT_WORKSPACE_CONTEXTS:
                    _count(f"prefill_resident_workspace_{keys}", n)
                if USE_SPLIT_WRITEBACK and keys in OVERLAP_WRITEBACK_CONTEXTS:
                    _count(f"prefill_overlap_writeback_{keys}", n)
                    if keys in RELATIVE_MASK_CONTEXTS:
                        _count(f"prefill_relative_mask_{keys}", n)
                from compact_full import PACKED_GUARD_CONTEXTS, USE_CONTIGUOUS_GUARD, USE_VECTOR_GUARD
                if USE_CONTIGUOUS_GUARD and USE_SPLIT_WRITEBACK and keys in (8192,16384):
                    _count(f"prefill_contiguous_guard_{keys}", n)
                    if keys in PACKED_GUARD_CONTEXTS:
                        _count(f"prefill_packed_guard_{keys}", n)
                        if USE_VECTOR_GUARD:
                            _count(f"prefill_vector_guard_{keys}", n)
                sample_keys = compact_sample_count(keys)
                _count(f"prefill_compact_samples_{keys}_{sample_keys}",n)
                if keys in PEAK_ONLY_SAMPLE_BY_CONTEXT:
                    _count(f"prefill_peak_calibration_{keys}",n)
                import cohort_plan_position64
                if keys in (24576,32768) and cohort_plan_position64.direct_heads(layer_name):
                    _count(f"prefill_direct_head_order_{keys}",n)
                elif cohort_plan_position64.USE_VECTOR_BUCKETS:
                    _count(f"prefill_compact_vector_buckets_{keys}",n)
                if _audit_prefill and keys in (24576,32768):
                    from pv_features import POLICY,layer_number
                    if POLICY:
                        _count(f"prefill_pv_budget_{keys}_{layer_number(layer_name)}",n)
                if SAMPLE_MASS_COMPENSATION and keys > 8192 and sample_keys < 192:
                    _count(f"prefill_compact_rebase_{keys}",n)
                if keys != 8192:
                    _count(f"prefill_compact_history_extra_{HISTORY_P_EXTRA}",n)
                if keys == 8192:
                    _count(f"prefill_compact_first_shift_{SHORT_P_SHIFT}", n)
                if SHORT_LONG_FIRST and keys <= 24576:
                    _count("prefill_compact_long_first", n)
                if USE_SPLIT_WRITEBACK:
                    _count(f"prefill_split_mass_write_{keys}", n)
                if USE_VISIBLE_PREFIX and keys==n:
                    _count(f"prefill_visible_prefix_calibration_{keys}", n)
                if _audit_prefill:
                    _prefill[f"prefill_repaired_tiles_{keys}"] += sum(len(tiles) for _,tiles in plan)
                if USE_DENSE_DENOMINATOR:
                    _count(f"prefill_dense_denominator_{keys}", n)
                if plan:
                    _count(f"prefill_compact_fallback_{keys}", n)
                    if keys in STRIDED_REPAIR_CONTEXTS and keep_token_q:
                        _count(f"prefill_strided_repair_{keys}", n)
                    for bit, reason in ((1, "low_mass"), (2, "fp16_upper"), (4, "invalid_merge")):
                        if bool((flags & bit).any()):
                            _count(f"prefill_compact_{keys}_{reason}", n)
                    _count("prefill_stable_range_fallback", n)
                    for _, tiles in plan:
                        _count("prefill_stable_range_repaired_window", query_window)
                        for head in {head for head, _ in tiles}:
                            _count("prefill_stable_range_repaired_head_window", query_window)
                        for _ in tiles:
                            _count("prefill_stable_range_repaired_query_tile", 128)
                else:
                    _count("prefill_guarded_banded", n)
                return
            _count("prefill_compact_tail_scale_guard", n)
        q = q.contiguous()
        sample_guard = _PREFILL_CALIBRATED_ANCHOR and (keys in (24576, 32768) or keys in _PREFILL_SHORT_COHORT)
        head_guard = torch.empty((n // query_window, q.size(0)), device=q.device,
                                 dtype=torch.uint8 if sample_guard else torch.bool)
        history_span = {8192: 2048, 16384: 4096, 24576: 4096, 32768: 16384}[keys]
        fold_visible = keys >= 16384
        if keys in _PREFILL_FRINGE_CONTEXTS and native_range:
            from factor_panels import prep_factor_panels
            from history_fringe import build_fringe

            if _PREFILL_BATCHED_WINDOWS:
                from batched_fringe import build_batched_fringe

                use_native_history = _PREFILL_NATIVE_HISTORY
                sampled = use_native_history and sample_guard
                bounded = sampled and _PREFILL_ANCHOR_BOUNDS
                split_pack = bounded and _PREFILL_SPLIT_P_PACK
                vector_scale = split_pack and _PREFILL_VECTOR_SCALE
                cohort = vector_scale and _PREFILL_COHORT
                grouped_launch = cohort and _PREFILL_GROUPED_LAUNCH
                key384 = _PREFILL_KEY384 if grouped_launch else False
                panels = None if vector_scale else prep_factor_panels(qsteps, ksteps, depth=16)
                compute = build_batched_fringe(q, k, values, qsteps, ksteps, panels, target, head_guard,
                                               native_depth=2 if use_native_history else None,
                                               native_rows=256, online=sampled, sampled=sampled, bounded=bounded,
                                               split_pack=split_pack, vector_scale=vector_scale, cohort=cohort, grouped_launch=grouped_launch, key384=key384)
                if use_native_history:
                    _count("prefill_sdnn_history_ring", n)
                    _count(f"prefill_sdnn_history_context_{keys}", n)
                    if grouped_launch:
                        _count("prefill_grouped_cohort", n)
                    if key384:
                        _count("prefill_cohort_key384", n)
                    if key384 == "tile-bound":
                        _count("prefill_key384_tile_bound", n)
                        if os.environ.get("FLAGOS_P800_HISTORY_PAIR_REUSE") == "1":
                            _count("prefill_history_pair_reuse", n)
                        if compute.history_symbol in ("history_q512_k384_subgroup32","history_q512_k384_scaled_causal_pv",
                                                      "p800_k512_clip","p800_dma_guard_adaptive"):
                            _count("prefill_history_subgroup32", n)
                        if compute.history_symbol in (
                            "history_q512_k384_scaled_causal_pv","p800_k512_clip","p800_dma_guard_adaptive"
                        ):
                            if compute.history_symbol in ("p800_k512_clip","p800_dma_guard_adaptive"):
                                _count("prefill_causal_tile_candidate",n)
                            if compute.history_symbol == "p800_dma_guard_adaptive":
                                _count("prefill_dma_guard_adaptive",n)
                                if compute.p_shift:
                                    _count(f"prefill_p_origin_shift_{compute.p_shift}",n)
                            _count("prefill_fused_causal", n)
                            _count(f"prefill_reciprocal_pv_context_{keys}", n)
                        if compute.cost_order:
                            _count("prefill_pv_cost_order", n)
                            if keys < 32768:
                                _count("prefill_short_cost_order", n)
                    if cohort:
                        _count("prefill_range_cohort", n)
                    if vector_scale:
                        _count("prefill_vector_scale", n)
                    if split_pack:
                        _count("prefill_sampled_split_pack", n)
                    if bounded:
                        _count("prefill_sampled_bound", n)
                    if sampled:
                        _count("prefill_sampled_anchor", n)
                        _count(f"prefill_sampled_anchor_{keys}", n)
                _count("prefill_batched_windows", n)
            else:
                compute = build_fringe(q, k, values, qsteps, ksteps, panels, target, head_guard,
                                       384, fold_history=True, adapt_tail=True,
                                       early_value=_PREFILL_HISTORY_EARLY_VALUE)
            if _PREFILL_HISTORY_EARLY_VALUE:
                _count("prefill_history_early_value", n)
            _count("prefill_history_fringe384", n)
            _count(f"prefill_fringe384_context_{keys}", n)
        else:
            compute, _, _ = build_banded(
                q, k, values, qsteps, ksteps, 128, 256, query_window,
                history_span // 256, False, False, 2,
                output=target, native_range=native_range, trim_tail=True, cache_masks=True,
                pair="head" if keys >= 8192 else None, interleave=True,
                anchor=0.0 if native_range else 6.0, mask_after_exp=native_range,
                head_guard=head_guard, late_mass=True, direct_merge=True, history_tile=(64, 512),
                fold_visible=fold_visible, window_guard=not _PREFILL_SKIP_WINDOW_GUARD,
                merge_rows=_PREFILL_MERGE_ROWS)
        if _PREFILL_SKIP_WINDOW_GUARD:
            _count("prefill_output_merge_candidate", n)
        _count("prefill_late_mass", n)
        _count("prefill_direct_merge", n)
        _count("prefill_wide_history", n)
        _count(f"prefill_history_span_{history_span}", n)
        if fold_visible:
            _count("prefill_folded_visible", n)
        if native_range:
            _count("prefill_saturated_exp", n)
            _count("prefill_zero_anchor", n)
        if keys >= 8192:
            _count("prefill_paired_kv", n)
        compute()
        flagged_heads = head_guard.cpu()
        bad_windows = flagged_heads.any(dim=1).nonzero(as_tuple=True)[0].tolist()
        if not bad_windows:
            _count("prefill_guarded_banded", n)
            return
        repair_plan = tuple(
            (index * query_window, tuple(flagged_heads[index].nonzero(as_tuple=True)[0].tolist()))
            for index in bad_windows
        )
        symbol=getattr(compute, "history_symbol", None)
        if symbol in ("history_q512_k384_scaled_causal_pv","p800_k512_clip","p800_dma_guard_adaptive"):
            from sparse_stable_causal import build as build_sparse
        if symbol == "p800_dma_guard_adaptive":
            tiled_plan=[]
            for start,heads in repair_plan:
                tiles=[]
                for head in heads:
                    active=int(flagged_heads[start//query_window,head])>>4
                    # The first causal-only window carries the original guard.
                    tile_mask=active or 15
                    tiles.extend((head,tile) for tile in range(4) if (tile_mask>>tile)&1)
                tiled_plan.append((start,tuple(tiles)))
                for _ in tiles:
                    _count("prefill_stable_range_repaired_query_tile",128)
            build_sparse(q,k,values,qsteps,ksteps,128,256,query_window,
                         tiled_plan,target,selected_tiles=True)()
        else:
            build_sparse(q, k, values, qsteps, ksteps, 128, 256, query_window, repair_plan, target)()
        _count("prefill_stable_range_fallback", n)
        for start, heads in repair_plan:
            _count("prefill_stable_range_repaired_window", query_window)
            for head in heads:
                _count("prefill_stable_range_repaired_head_window", query_window)
                if sample_guard and _PREFILL_BATCHED_WINDOWS and native_range:
                    reason = int(flagged_heads[start // query_window, head])
                    for bit, name in ((1, "low_mass"), (2, "fp16_upper"), (4, "invalid_merge")):
                        if reason & bit:
                            _count(f"prefill_sampled_guard_{name}", query_window)
        return
    q = q.contiguous()
    repair = tuple(range(0, n, query_window))
    compute, _, _ = build_stable(
        q, k, values, qsteps, ksteps, 128, 256, query_window, True, output=target, packed=True)
    compute(window_starts=repair)
    _count("prefill_stable_range_fallback", n)
    for start in repair:
        _count("prefill_stable_range_repaired_window", query_window)


def _attention(self, layer, query, key, value, kv_cache, attn_metadata, k_scale=1.0, v_scale=1.0,
               output=None, output_scale=None, output_block_scale=None):
    metadata = attn_metadata
    flat_shape = (-1, self.num_heads * self.head_size)
    if output is None:
        output = torch.empty_like(query)
    if metadata is None:
        return output.zero_().view(flat_shape)
    if (not metadata.causal or metadata.is_spec_decode or self.kv_sharing_target_layer_name is not None
            or output_scale is not None or output_block_scale is not None):
        raise ValueError("Expected local causal Qwen3 paged Attention")
    n = metadata.num_actual_tokens
    profile = _PREFILL_ATTENTION_TIMING is not None and metadata.num_prefill_tokens == 8192 and n == 8192
    if profile:
        started, written, ended = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        started.record()
    # vLLM switches from its temporary profiling cache to the resident cache.
    # Views must follow the backing allocation before Decode capture as well.
    scale_head_major = (os.environ.get("FLAGOS_P800_RESIDENT_DECODE_SCALES") == "1"
                        and kv_cache.shape[-3:] == (128, 4, 128))
    cache_key = (kv_cache.data_ptr(), kv_cache.shape, kv_cache.stride(), kv_cache.dtype, scale_head_major)
    cached = getattr(layer, "_flagos_cache_views", None)
    if cached is None or cached[0] != cache_key:
        k_storage, v_storage = kv_cache.unbind(0)
        pages = tuple(view_reserved_kv_page(storage, 8, scale_head_major=scale_head_major)
                      for storage in (k_storage, v_storage))
        cached = (cache_key, pages)
        layer._flagos_cache_views = cached
    k_pages, v_pages = cached[1]
    q = query.view(-1, self.num_heads, self.head_size)[:n]
    k = key.view(-1, self.num_kv_heads, self.head_size)[:n]
    v = value.view(-1, self.num_kv_heads, self.head_size)[:n]
    target = output.view(-1, self.num_heads, self.head_size)[:n]
    decode = metadata.num_prefill_tokens == 0
    page_capacity = metadata.block_tables.shape[1] * k_pages.codes.shape[1]
    if not decode and int(metadata.max_kv_len) in _PREFILL_VECTOR_QPACK_CONTEXTS and q.shape==(8192,32,128):
        from q_pack_vector import pack_prefill_query_vector

        encoded_query = pack_prefill_query_vector(q)
        _count(f"prefill_vector_qpack_{int(metadata.max_kv_len)}",n)
    else:
        encoded_query = None if decode else try_prefill_query_pack(q)
    if encoded_query is not None:
        _count("prefill_query_word_pack", n)
    slots = metadata.slot_mapping
    if slots.numel() != n:
        slots = slots[:n]
    encoded = quantize_qkv_to_paged(q, k, v, slots, k_pages, v_pages, encoded_query=encoded_query)
    if profile:
        written.record()
    if decode:
        low_bit_paged_attention(
            encoded, k_pages, v_pages, metadata.block_tables, metadata.seq_lens_tensor,
            metadata.query_start_loc, max_query_len=1, max_seq_len=page_capacity,
            softmax_scale=self.scale, pv_int8=False, block_queries=32, block_keys=64,
            keys_per_split=512, num_stages=1, output_dtype=output.dtype, out=target,
        )
    else:
        _native_prefill(encoded, k_pages, v_pages, metadata, self.scale, target,
                        layer_name=getattr(layer,"layer_name",None))
        _count("prefill_native_int8_qk", n)
    if scale_head_major:
        _count("prefill_direct_scale_write", n)
    _count("kv_write", n)
    _count("attention_softmax", n)
    if profile:
        ended.record()
        _PREFILL_ATTENTION_TIMING.append((int(metadata.max_kv_len),started,written,ended))
    return output.view(flat_shape)


def _install_decode_qk_norm_rope(attention_cls):
    from .decode_qk_norm_rope import decode_qk_norm_rope

    original_forward = attention_cls.forward

    @wraps(original_forward)
    def forward(self, positions, hidden_states):
        rope = self.rotary_emb
        if (
            hidden_states.shape != (1, 2048)
            or hidden_states.dtype != torch.bfloat16
            or hidden_states.device.type != "cuda"
            or self.head_dim != 128 or self.q_size != 4096 or self.kv_size != 512
            or positions.numel() != 1 or positions.dtype != torch.int64
            or positions.device != hidden_states.device or not positions.is_contiguous()
            or not getattr(rope, "is_neox_style", False)
            or getattr(rope, "rotary_dim", None) != 128
            or getattr(rope, "use_flashinfer", False)
            or getattr(self, "split_norm_rope", None) is not None
        ):
            return original_forward(self, positions, hidden_states)

        gamma_q = self.q_norm.weight
        gamma_k = self.k_norm.weight
        cossin = rope._match_cos_sin_cache_dtype(hidden_states)
        if (
            cossin.ndim != 2 or cossin.shape[1] != 128
            or any(x.dtype != torch.bfloat16 or not x.is_contiguous() or
                   x.device != hidden_states.device or x.data_ptr() % 64
                   for x in (gamma_q, gamma_k, cossin))
        ):
            return original_forward(self, positions, hidden_states)

        qkv, _ = self.qkv_proj(hidden_states)
        if qkv.shape != (1, 5120) or not qkv.is_contiguous() or qkv.data_ptr() % 64:
            raise RuntimeError("The P800 W8A8 QKV projection returned an unexpected layout")
        q, k = decode_qk_norm_rope(qkv, gamma_q, gamma_k, cossin, positions,
                                   self.q_norm.variance_epsilon, self.k_norm.variance_epsilon)
        _count("decode_qk_norm_rope", 1)
        context = self.attn(q, k, qkv[:, 4608:])
        output, _ = self.o_proj(context)
        return output

    attention_cls.forward = forward



@cache
def _install():
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer
    from vllm_xpu.model_executor.layers.quantization.compressed_tensors_moe import (
        KunlunCompressedTensorsW8A8Int8MoEMethod,
    )
    from vllm_xpu.model_executor.layers.quantization.kernels.scaled_mm.cutlass import (
        KunlunCutlassScaledMMLinearKernel,
    )
    from vllm_xpu.v1.attention.backends.kunlun_attention import KunlunAttentionBackend, KunlunAttentionImpl

    decoder_init = Qwen3MoeDecoderLayer.__init__
    load_dense = KunlunCutlassScaledMMLinearKernel.process_weights_after_loading
    load_moe = KunlunCompressedTensorsW8A8Int8MoEMethod.process_weights_after_loading

    @wraps(decoder_init)
    def init_decoder(self, *args, **kwargs):
        decoder_init(self, *args, **kwargs)
        self.input_layernorm._flagos_quantize = True
        self.post_attention_layernorm._flagos_quantize = True

    def publish_dense_scales(self, layer):
        # The vendor loader converts quantization steps to maxima for its GEMM.
        layer._flagos_weight_scale = layer.weight_scale.detach().clone().contiguous()
        load_dense(self, layer)

    def publish_moe_scales(self, layer):
        # vLLM's quantization.utils.replace_parameter may update the old
        # tensor in-place. The Kunlun plugin converts step sizes to maxima
        # on load. Both Gate and Up use w13, so borrowing this storage can
        # amplify a whole expert by roughly 127**3. Keep the manifest's
        # original W8A8 step units for both Prefill and captured Decode.
        gate = layer.w13_weight_scale.detach().contiguous()
        down = layer.w2_weight_scale.detach().contiguous()
        layer._flagos_gate_scale = gate.clone()
        layer._flagos_down_scale = down.clone()
        layer._flagos_expert_bounds = torch.arange(
            layer.w13_weight.shape[0] + 1, device=layer.w13_weight.device, dtype=torch.int32
        )
        load_moe(self, layer)
        if os.environ.get("P800_MOE_SCALE_AUDIT") == "1":
            # Load-only proof. Do not instrument the timed inference loop.
            for label,old,steps,vendor in (
                ("gate_up",gate,layer._flagos_gate_scale,layer.w13_weight_scale),
                ("down",down,layer._flagos_down_scale,layer.w2_weight_scale),
            ):
                alias=old.data_ptr()==vendor.data_ptr()
                independent=steps.data_ptr()!=vendor.data_ptr()
                match=torch.equal(steps*127.,vendor)
                old_changed=not torch.equal(steps,old)
                print("P800_MOE_SCALE_AUDIT",label,alias,independent,match,old_changed,flush=True)
                if not (independent and match):
                    raise RuntimeError("Unexpected P800 expert weight scale units")

    if os.environ.get("FLAGOS_P800_REUSE_PAGE_COUNTS") == "1":
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeModel

        from quant_attention.kunlun_decode import share_decode_page_counts

        model_forward = Qwen3MoeModel.forward

        @wraps(model_forward)
        def forward_with_shared_pages(self, *args, **kwargs):
            with share_decode_page_counts():
                return model_forward(self, *args, **kwargs)

        Qwen3MoeModel.forward = forward_with_shared_pages

    if os.environ.get("FLAGOS_P800_DECODE_QK_NORM_ROPE") == "1":
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeAttention

        _install_decode_qk_norm_rope(Qwen3MoeAttention)

    RMSNorm.forward = _norm
    Qwen3MoeDecoderLayer.__init__ = init_decoder
    KunlunCutlassScaledMMLinearKernel.process_weights_after_loading = publish_dense_scales
    KunlunCutlassScaledMMLinearKernel.apply_weights = _dense
    KunlunCompressedTensorsW8A8Int8MoEMethod.process_weights_after_loading = publish_moe_scales
    KunlunCompressedTensorsW8A8Int8MoEMethod.apply = _moe
    KunlunAttentionBackend.get_kv_cache_shape = staticmethod(_cache_shape)
    KunlunAttentionImpl.forward = _attention


class PortableWorker(XPUWorker):
    _flagos_portable_worker = True

    def load_model(self, *args, **kwargs):
        _install()
        return super().load_model(*args, **kwargs)
