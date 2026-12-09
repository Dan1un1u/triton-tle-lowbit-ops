"""Bind the shared Qwen3 W8A8 operators to the S5000 vLLM workers."""

import os
from collections import Counter
from functools import cache, wraps

import torch

from lowbit_ops.ops.rmsnorm.kernels import rmsnorm_bf16
from lowbit_ops.ops.swiglu import swiglu_int8
from lowbit_ops.ops.attention.kernels import low_bit_paged_attention
from lowbit_ops.ops.attention.cache import quantize_qkv_to_paged, quantize_token_heads, view_reserved_kv_page, write_paged_kv
from lowbit_ops.quantization.tensors import QuantizedRows, quantize_rows
from lowbit_ops.backends.mthreads_s5000.decode_dot4 import decode_dot4, prepare_weight_sums
from lowbit_ops.backends.mthreads_s5000.fused_decode_down import fused_down
from lowbit_ops.backends.mthreads_s5000.gate_pair_runtime import fused_gate_swiglu
from lowbit_ops.ops.gemm.kernels import expert_row_tiles, grouped_int8_gemm, indexed_expert_int8_gemm, scaled_int8_gemm

from lowbit_ops.backends.mthreads_s5000.activation_quant import quantize_activation
from lowbit_ops.backends.mthreads_s5000.decode_attention import decode_paged_attention
from lowbit_ops.backends.mthreads_s5000.decode_head_major_key import decode_paged_attention as decode_head_major_key
from lowbit_ops.backends.mthreads_s5000.moe_routes import combine_routes, prepare_routes
from lowbit_ops.backends.mthreads_s5000.prefill_experts import expert_plan, prefill_expert_projection
from lowbit_ops.backends.mthreads_s5000.prefill_swiglu import packed_gate_swiglu_int8, prefill_swiglu_int8
from lowbit_ops.backends.mthreads_s5000 import native_prefill_experts as native_prefill_experts
from lowbit_ops.backends.mthreads_s5000.route_counting import count_routes
from lowbit_ops.backends.mthreads_s5000.native_prefill_experiment import prefill_paged_attention


_norm_outputs = {}
_prefill = Counter()
_decode_capture = Counter()
_indexed_moe_decode = False
_fused_decode_down = os.environ.get('FLAGOS_S5000_FUSED_DECODE_DOWN') == '1'
_fused_decode_gate_swiglu = os.environ.get("FLAGOS_S5000_FUSED_DECODE_GATE_SWIGLU") == "1"
_wide_decode_o_quantization = os.environ.get("FLAGOS_S5000_DECODE_O_QUANT_WARPS") == "8"
_wide_decode_rmsnorm = os.environ.get("FLAGOS_S5000_DECODE_RMSNORM_WARPS") == "16"


def _count(operation, rows):
    if rows > 1:
        _prefill[operation] += 1
    elif rows == 1 and torch.cuda.is_current_stream_capturing():
        _decode_capture[operation] += 1


def begin_request():
    _prefill.clear()


def finish_request():
    return {"prefill": dict(_prefill), "decode_capture": dict(_decode_capture)}


def _activation(value, *, num_warps=4):
    normalized = _norm_outputs.pop(value.data_ptr(), None)
    if normalized is not None:
        return normalized
    rows = value.reshape(-1, value.shape[-1]).contiguous()
    if (rows.device.type == "musa" and rows.size(0) and rows.size(1) in (2048, 4096)
            and rows.dtype in (torch.bfloat16, torch.float16)):
        if num_warps == 8:
            _count("wide_decode_o_quantization", rows.size(0))
        return quantize_activation(rows, num_warps=num_warps)
    encoded = quantize_rows(rows)
    return encoded.codes, encoded.scales


class SharedW8A8Int8LinearKernel:
    def __init__(self, c, w_q_param_name, w_s_param_name, i_s_param_name, i_zp_param_name, azp_adj_param_name):
        if not c.is_channelwise or c.is_static_input_scheme or not c.input_symmetric:
            raise ValueError("S5000 shared W8A8 requires channelwise weights and dynamic symmetric activations")
        self.weight = w_q_param_name
        self.scale = w_s_param_name

    def process_weights_after_loading(self, layer):
        if getattr(layer, self.weight).dtype != torch.int8:
            raise ValueError("expected the signed INT8 checkpoint weights")
        sums = prepare_weight_sums(getattr(layer, self.weight))
        if sums is not None:
            layer.register_buffer("_flagos_decode_weight_sums", sums, persistent=False)

    def apply_weights(self, layer, x, bias=None):
        if bias is not None:
            raise ValueError("Qwen3 W8A8 projections are bias-free")
        prefix = getattr(layer, "prefix", "")
        use_wide_quantization = (
            _wide_decode_o_quantization and prefix.endswith(".o_proj")
            and x.shape[-1] == 4096 and x.numel() == 4096
            and x.dtype == torch.bfloat16 and x.device.type == "musa"
        )
        codes, scales = _activation(x, num_warps=8 if use_wide_quantization else 4)
        if prefix.endswith(".qkv_proj"):
            _count("qkv", codes.size(0))
        elif prefix.endswith(".o_proj"):
            _count("o_proj", codes.size(0))
        else:
            _count("linear", codes.size(0))
        weight, weight_scale = getattr(layer, self.weight), getattr(layer, self.scale)
        sums = getattr(layer, "_flagos_decode_weight_sums", None)
        result = decode_dot4(codes, weight, scales, weight_scale, sums, x.dtype)
        if result is None:
            result = scaled_int8_gemm(codes, weight, scales, weight_scale, output_dtype=x.dtype)
        else:
            _count("packed_decode_projection", 1)
        return result.view(*x.shape[:-1], weight.size(0))


def _fallback_gate_activation(layer, gates):
    if getattr(layer, "_flagos_gate_shared", False):
        return packed_gate_swiglu_int8(gates)
    return swiglu_int8(gates)


def _sorted_expert_rows(layer, codes, scales, ids, dtype, fuse_routes):
    use_tme = (codes.shape == (8192, 2048) and ids.numel() == 65536
               and layer.w13_weight.shape == (128, 1536, 2048) and layer.w2_weight.shape == (128, 2048, 768)
               and layer.w13_weight.is_contiguous() and layer.w2_weight.is_contiguous()
               and layer.w13_weight.data_ptr() % 16 == 0 and layer.w2_weight.data_ptr() % 16 == 0)
    use_indexed_plan = (use_tme and fuse_routes and dtype == torch.bfloat16
                        and ids.shape == (8192, 8) and ids.is_contiguous()
                        and ids.dtype in (torch.int32, torch.int64))
    if use_indexed_plan:
        order, counts = count_routes(ids)
    else:
        flat = ids.reshape(-1).long()
        order = flat.argsort(stable=True)
        counts = torch.zeros(layer.global_num_experts, dtype=torch.int32, device=codes.device)
        counts.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.int32))
    if fuse_routes:
        gathered_codes, gathered_scales, inverse = prepare_routes(codes, scales, order, ids.size(1))
    else:
        tokens = order // ids.size(1)
        gathered_codes, gathered_scales = codes.index_select(0, tokens), scales.index_select(0, tokens)
    if use_indexed_plan and native_prefill_experts.enabled():
        plan = expert_plan(counts, gathered_codes.size(0), block=256)
        project = native_prefill_experts.project
        separate_gate = native_prefill_experts.use_packed_gate and hasattr(layer, "_flagos_packed_gate_weight")
        shared_gate = getattr(layer, "_flagos_gate_shared", False)
        packed_gate = separate_gate or shared_gate
        gate_weight = layer._flagos_packed_gate_weight if separate_gate else layer.w13_weight
        gate_scale = layer._flagos_packed_gate_scale if separate_gate else layer.w13_weight_scale
        gates = project(gathered_codes, gate_weight, gathered_scales, gate_scale, plan, packed_gate=packed_gate)
        if packed_gate:
            _count("prefill_gate_column_pack", codes.size(0))
        if shared_gate:
            _count("prefill_gate_shared_layout", codes.size(0))
        down_codes, down_scales = prefill_swiglu_int8(gates)
        packed = native_prefill_experts.use_packed_down and hasattr(layer, "_flagos_packed_down_weight")
        down_weight = layer._flagos_packed_down_weight if packed else layer.w2_weight
        down_scale = layer._flagos_packed_down_scale if packed else layer.w2_weight_scale
        down = project(down_codes, down_weight, down_scales, down_scale, plan, down=True, packed_down=packed)
        return down, inverse
    if use_indexed_plan:
        plan = expert_plan(counts, gathered_codes.size(0))
        gates = prefill_expert_projection(
            gathered_codes, layer.w13_weight, gathered_scales, layer.w13_weight_scale, plan, dtype,
        )
        down_codes, down_scales = _fallback_gate_activation(layer, gates)
        down = prefill_expert_projection(
            down_codes, layer.w2_weight, down_scales, layer.w2_weight_scale, plan, dtype,
        )
        return down, inverse

    block_shape = (128, 128, 128) if use_tme else (32, 32, 64)
    offsets = expert_row_tiles(counts, block_m=block_shape[0])
    gates = grouped_int8_gemm(
        gathered_codes, layer.w13_weight, gathered_scales,
        layer.w13_weight_scale, offsets, output_dtype=dtype, block_shape=block_shape,
    )
    down_codes, down_scales = _fallback_gate_activation(layer, gates)
    down = grouped_int8_gemm(
        down_codes, layer.w2_weight, down_scales, layer.w2_weight_scale, offsets,
        output_dtype=dtype, block_shape=block_shape,
    )
    if fuse_routes:
        return down, inverse
    routed = torch.empty_like(down)
    routed.index_copy_(0, order, down)
    return routed, None


def _shared_experts(layer, x, weights, ids):
    if layer.global_num_experts != layer.w13_weight.size(0) or layer.apply_router_weight_on_input:
        raise ValueError("the S5000 shared path requires local Qwen3 experts and output routing weights")
    codes, scales = _activation(x)
    fuse_routes = (codes.size(0) in (1, 8192) and codes.size(1) == 2048 and ids.size(1) == 8
                   and weights.shape == ids.shape and weights.dtype == torch.float32 and weights.is_contiguous()
                   and codes.is_contiguous() and scales.is_contiguous())
    inverse = None
    fused = None
    if _indexed_moe_decode and codes.size(0) == 1:
        # All routes consume the same input token. Read each selected expert
        # directly and retain router order through Gate/Up, SwiGLU and Down.
        routes = ids.reshape(-1).contiguous()
        sums = getattr(layer, "_flagos_decode_gate_sums", None)
        activated = None
        shared_gate = getattr(layer, "_flagos_gate_shared", False)
        if _fused_decode_gate_swiglu and fuse_routes:
            activated = fused_gate_swiglu(codes, layer.w13_weight, scales, layer.w13_weight_scale,
                                          sums, routes, x.dtype, packed_weight=shared_gate)
        if activated is None:
            gates = decode_dot4(codes, layer.w13_weight, scales, layer.w13_weight_scale, sums, x.dtype, routes)
            if gates is None:
                gates = indexed_expert_int8_gemm(
                    codes, layer.w13_weight, scales, layer.w13_weight_scale, routes, output_dtype=x.dtype,
                )
            else:
                _count("packed_decode_gate", 1)
            activated = _fallback_gate_activation(layer, gates)
        else:
            _count("fused_decode_gate_swiglu", 1)
            if shared_gate:
                _count("decode_gate_shared_layout", 1)
        down_codes, down_scales = activated
        if _fused_decode_down and fuse_routes:
            fused = fused_down(
                down_codes, layer.w2_weight, down_scales, layer.w2_weight_scale,
                getattr(layer, "_flagos_decode_down_sums", None), routes, weights,
            )
        if fused is None:
            routed = indexed_expert_int8_gemm(
                down_codes, layer.w2_weight, down_scales, layer.w2_weight_scale, routes, output_dtype=x.dtype,
            )
        else:
            _count("fused_decode_down", 1)
        _count("indexed_moe", 1)
    else:
        routed, inverse = _sorted_expert_rows(layer, codes, scales, ids, x.dtype, fuse_routes)
    for op in ("gate_up", "swiglu", "down"):
        _count(op, x.size(0))
    if fused is not None:
        return fused
    if fuse_routes:
        return combine_routes(routed, weights, inverse)
    return (routed.view(x.size(0), ids.size(1), -1).float() * weights[..., None]).sum(1).to(x.dtype)


def _install_v028_quantization(linear):
    from compressed_tensors.quantization import QuantizationStrategy
    from vllm.model_executor.kernels.linear import Int8ScaledMMLinearLayerConfig
    from vllm.model_executor.layers.fused_moe.config import int8_w8a8_moe_quant_config
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
        compressed_tensors_moe_w8a8_int8 as moe,
    )

    def init_linear(is_channelwise, is_static_input_scheme, input_symmetric, module_name):
        layer_config = Int8ScaledMMLinearLayerConfig(
            is_channelwise=is_channelwise, is_static_input_scheme=is_static_input_scheme,
            input_symmetric=input_symmetric,
        )
        return SharedW8A8Int8LinearKernel(
            layer_config, "weight", "weight_scale", "input_scale", "input_zero_point", "azp_adj",
        )

    class SharedW8A8Int8MoEMethod(moe.CompressedTensorsW8A8Int8MoEMethod):
        def __init__(self, weight_quant, input_quant, moe, layer_name=None):
            # Reuse compressed-tensors weight registration with the shared expert
            # kernels' row-major INT8 format, and keep vLLM's Qwen3 router.
            CompressedTensorsMoEMethod.__init__(self, moe)
            if not (
                weight_quant.strategy == QuantizationStrategy.CHANNEL
                and input_quant.strategy == QuantizationStrategy.TOKEN
                and input_quant.dynamic and input_quant.symmetric
            ):
                raise ValueError("expected channelwise weights and dynamic symmetric activations")
            self.weight_quant = weight_quant
            self.input_quant = input_quant
            self.static_input_scales = False

        def get_fused_moe_quant_config(self, layer):
            return int8_w8a8_moe_quant_config(
                w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
                a1_scale=None, a2_scale=None,
                per_act_token_quant=True,
            )

        def process_weights_after_loading(self, layer):
            self.moe_quant_config = self.get_fused_moe_quant_config(layer)
            if native_prefill_experts.packing_enabled():
                packed = native_prefill_experts.pack_down_weights(layer.w2_weight, layer.w2_weight_scale)
                if packed is not None:
                    weight, scale = packed
                    layer.register_buffer("_flagos_packed_down_weight", weight, persistent=False)
                    layer.register_buffer("_flagos_packed_down_scale", scale, persistent=False)
            native_prefill_experts.configure_gate_weights(layer)
            sums = prepare_weight_sums(layer.w13_weight)
            if sums is not None:
                layer.register_buffer("_flagos_decode_gate_sums", sums, persistent=False)
            if _fused_decode_down:
                down_sums = prepare_weight_sums(layer.w2_weight)
                if down_sums is not None:
                    layer.register_buffer("_flagos_decode_down_sums", down_sums, persistent=False)

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
            if shared_experts is not None:
                raise ValueError("the S5000 shared path requires Qwen3 routed experts only")
            return _shared_experts(layer, x, topk_weights, topk_ids)

    linear.init_int8_linear_kernel = init_linear
    moe.CompressedTensorsW8A8Int8MoEMethod = SharedW8A8Int8MoEMethod


def _install_quantization(official_image):
    from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors as config
    from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors_moe as moe
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import compressed_tensors_w8a8_int8 as linear

    class SharedW8A8Int8Scheme(config.CompressedTensorsW8A8Int8):
        @classmethod
        def get_min_capability(cls):
            # The shared MUSA kernel replaces the NVIDIA-specific scaled-MM path.
            return 0

    # Apply these registrations only in the opt-in project worker. The native
    # arm keeps the original capability check and all stock kernel selection.
    if official_image:
        _install_v028_quantization(linear)
    else:
        class SharedW8A8Int8MoEMethod(moe.CompressedTensorsW8A8Int8MoEMethod):
            def apply(self, layer, x, router_logits):
                weights, ids, _ = layer.select_experts(hidden_states=x, router_logits=router_logits)
                return _shared_experts(layer, x, weights, ids)

        linear.choose_scaled_mm_linear_kernel = lambda cfg: SharedW8A8Int8LinearKernel
        moe.CompressedTensorsW8A8Int8MoEMethod = SharedW8A8Int8MoEMethod
    config.CompressedTensorsConfig.get_min_capability = classmethod(lambda cls: 0)
    config.CompressedTensorsW8A8Int8 = SharedW8A8Int8Scheme


def _install_norm():
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer

    original_init = Qwen3MoeDecoderLayer.__init__

    @wraps(original_init)
    def init_layer(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.input_layernorm.flagos_quantize = True
        self.post_attention_layernorm.flagos_quantize = True

    def norm(self, x, residual=None):
        if self.variance_size_override is not None:
            raise ValueError("the shared RMSNorm requires the full Qwen3 width")
        quantize = getattr(self, "flagos_quantize", False)
        wide = (
            _wide_decode_rmsnorm and quantize and x.device.type == "musa"
            and x.shape[-1] == 2048 and x.numel() == 2048
        )
        out, updated, encoded = rmsnorm_bf16(
            x, self.weight, self.variance_epsilon, residual=residual, quantize=quantize,
            pack_codes=wide, num_warps=16 if wide else 4,
        )
        if wide:
            _count("wide_decode_rmsnorm", 1)
        if encoded is not None:
            _norm_outputs[out.data_ptr()] = encoded
            _count("rmsnorm_int8", x.size(0))
        return out if residual is None else (out, updated)

    Qwen3MoeDecoderLayer.__init__ = init_layer
    RMSNorm.forward = norm


def _install_attention(official_image, tme_prefill):
    from vllm.platforms import current_platform
    from lowbit_ops.backends.mthreads_s5000.native_qkv_writeback import pending, tiled_v_enabled, write
    from lowbit_ops.backends.mthreads_s5000.prefill_qkv import quantize_prefill_qkv
    from lowbit_ops.backends.mthreads_s5000.kv_scale_layout import make_scale_views, mirror_scales, use_head_major_scales
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend, TritonAttentionImpl

    pages = {}
    head_major_key = os.environ.get("FLAGOS_S5000_KEY_HEAD_MAJOR") == "1"

    def cache_order(include_num_layers_dimension=False):
        if include_num_layers_dimension:
            return 0, 2, 1, 3, 4, 5
        return 1, 0, 2, 3, 4

    def cache_shape(num_blocks, block_size, num_kv_heads, head_size, cache_dtype_str="auto"):
        # Retain the shared writer's independently addressable K and V planes.
        return num_blocks, 2, block_size, num_kv_heads, head_size

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None,
                output_scale=None, output_block_scale=None):
        if attn_metadata is None:
            return output.zero_()
        if attn_metadata.use_cascade or self.kv_sharing_target_layer_name is not None or (
            output_scale is not None or output_block_scale is not None
        ):
            raise ValueError("the shared S5000 path requires standard causal paged Attention")
        ptr = kv_cache.data_ptr()
        if ptr not in pages:
            key_storage, value_storage = kv_cache.unbind(1)
            transpose_v = tme_prefill and tuple(value_storage.shape[1:]) == (64, 4, 128)
            pages[ptr] = (
                view_reserved_kv_page(key_storage, 8, head_major=transpose_v and head_major_key),
                view_reserved_kv_page(value_storage, 8, transpose=transpose_v),
                make_scale_views(key_storage, value_storage) if transpose_v and use_head_major_scales else None,
            )
        k_pages, v_pages, head_scales = pages[ptr]
        meta = attn_metadata
        n = meta.num_actual_tokens
        decode = meta.max_query_len == 1
        slots = meta.slot_mapping[:n]
        encoded = None
        native_scales_written = False
        inputs = pending.get()
        if inputs is not None and inputs.attention is layer:
            if tme_prefill and n == inputs.qkv.size(0) and (decode == (n == 1)):
                mirror_in_writer = head_scales is not None and decode
                encoded = write(inputs, query[:n], slots, k_pages, v_pages, head_major_scales=mirror_in_writer)
                native_scales_written = encoded is not None and mirror_in_writer
            if encoded is None:
                query, key = inputs.normalize(query, key)
                _count("vendor_qk_norm_rope", inputs.qkv.size(0))
            else:
                _count("native_qkv_writeback", n)
                if k_pages.page_head_major:
                    _count("native_head_major_key_write", n)
                if tiled_v_enabled(n):
                    _count("native_qkv_v_page_tile", n)
                _count("fused_decode_qkv_cache" if decode else "fused_qkv_cache", n)
        if encoded is None and tme_prefill and not decode and n >= 1024:
            encoded = quantize_prefill_qkv(
                query[:n], key[:n], value[:n], slots, k_pages, v_pages, rows=32, warps=8, head_major_v=True,
            )
            if encoded is not None:
                _count("fused_qkv_cache", n)
        if encoded is None:
            if decode and n == 1:
                if tme_prefill:
                    encoded = quantize_prefill_qkv(
                        query[:n], key[:n], value[:n], slots, k_pages, v_pages,
                        rows=1, warps=1, head_major_v=True,
                    )
                    if encoded is not None:
                        _count("fused_decode_qkv_cache", n)
                if encoded is None:
                    encoded = quantize_qkv_to_paged(query[:n], key[:n], value[:n], slots, k_pages, v_pages)
            else:
                write_paged_kv(key[:n], value[:n], slots, k_pages, v_pages)
                encoded = quantize_token_heads(query[:n])
        if head_scales is not None:
            if not native_scales_written:
                mirror_scales(k_pages.scales, v_pages.scales, head_scales, slots)
            _count("head_major_scale_write", n)
        _count("kv_write", n)
        decode_attention = decode_head_major_key if k_pages.page_head_major else decode_paged_attention
        if decode and n == 1 and decode_attention(
            encoded, k_pages, v_pages, meta.block_table, meta.seq_lens, output[:n], self.scale, head_scales
        ):
            if k_pages.page_head_major:
                _count("decode_head_major_key", n)
            if head_scales is not None and meta.block_table.size(1) >= 514:
                _count("head_major_scale_decode", n)
            _count("attention_softmax", n)
            return output
        context = meta.block_table.size(1) * k_pages.codes.size(1) if decode else meta.max_seq_len
        if tme_prefill and not decode and meta.max_query_len == n and prefill_paged_attention(
            encoded, k_pages, v_pages, meta.block_table, meta.seq_lens, meta.query_start_loc, output[:n],
            context, self.scale,
        ):
            _count("attention_softmax", n)
            return output
        if k_pages.page_head_major:
            _count("head_major_key_fallback", n)
            k_pages = QuantizedRows(k_pages.codes.contiguous(), k_pages.scales.contiguous(),
                                    k_pages.width, k_pages.bits)
        tme_decode = tme_prefill and decode and k_pages.codes.size(1) == 64
        query_tile, decode_split = (16, 512) if tme_decode else (32, 256)
        low_bit_paged_attention(
            encoded, k_pages, v_pages, meta.block_table, meta.seq_lens, meta.query_start_loc,
            max_query_len=meta.max_query_len, max_seq_len=context, softmax_scale=self.scale,
            block_queries=query_tile, block_keys=64, keys_per_split=decode_split if decode else None,
            pv_int8=False, output_dtype=output.dtype, out=output[:n], musa_tme=tme_prefill,
        )
        _count("attention_softmax", n)
        return output

    def backend(cls, selected_backend, attn_selector_config):
        return "vllm.v1.attention.backends.triton_attn.TritonAttentionBackend"

    if official_image:
        TritonAttentionBackend.get_kv_cache_shape = staticmethod(cache_shape)
        TritonAttentionBackend.forward_includes_kv_cache_update = True
    else:
        type(current_platform).get_attn_backend_cls = classmethod(backend)
    TritonAttentionBackend.get_kv_cache_stride_order = staticmethod(cache_order)
    forward._flagos_qkv_writeback = True
    TritonAttentionImpl.forward = forward


@cache
def install(official_image=False, attention_only=False, indexed_moe_decode=False, tme_prefill=False):
    from vllm.platforms import current_platform

    global _indexed_moe_decode
    if current_platform.device_type != "musa":
        raise RuntimeError("the S5000 runtime requires the vendor MUSA platform")
    _indexed_moe_decode = indexed_moe_decode
    if not attention_only:
        _install_quantization(official_image)
        _install_norm()
        vendor_qk_mode = os.environ.get("FLAGOS_S5000_VENDOR_QK_ROPE", "all")
        if official_image and vendor_qk_mode in ("all", "decode", "prefill"):
            from lowbit_ops.backends.mthreads_s5000.vendor_qk_rope import install as install_vendor_qk_rope

            install_vendor_qk_rope(_count, vendor_qk_mode)
        if official_image and os.environ.get("FLAGOS_S5000_DECODE_ROUTER_PROJECTION", "1") == "1":
            from lowbit_ops.backends.mthreads_s5000.router_projection import install as install_router

            install_router(_count)

        if official_image and os.environ.get("FLAGOS_S5000_DECODE_ROUTER_TOPK", "0") == "1":
            from lowbit_ops.backends.mthreads_s5000.router_topk import install as install_topk

            install_topk(_count)
    _install_attention(official_image, tme_prefill)
