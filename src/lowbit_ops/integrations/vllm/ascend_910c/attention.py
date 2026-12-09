"""Opt-in paged TLE self-attention for the project's pinned vLLM-Ascend runtime."""

import json
import logging
import math
import os
from importlib.metadata import version

import torch

_installed = False
_observed = set()
_PREFILL_MODES = ("direct", "reused", "staged")
_DECODE_MODES = ("direct", "split512")


def forward_reserved_paged(
    query, key, value, kv_cache, block_table, seq_lens, query_start_loc, slot_mapping,
    output, *, num_actual_tokens, max_query_len, max_seq_len=None, scale, bits, log2=False,
    prefill_mode="direct", decode_mode="direct", static_decode=False,
    value_head_scales=None, pv_int8=True, running_max=False, paired_pv=False, carry_pv=False,
):
    """Read/write the runtime's existing pages and return its provided output buffer."""
    from lowbit_ops.ops.attention.kernels import low_bit_paged_attention
    from lowbit_ops.ops.attention.cache import quantize_qkv_to_paged, quantize_token_heads, view_reserved_kv_page

    if prefill_mode not in _PREFILL_MODES:
        raise ValueError("prefill_mode must be direct, reused or staged")
    if decode_mode not in _DECODE_MODES:
        raise ValueError("decode_mode must be direct or split512")
    if carry_pv and not paired_pv:
        raise ValueError("carry_pv requires paired prefill PV")
    if query.ndim != 3 or output.numel() != query.numel() or not output.is_contiguous():
        raise ValueError("expected contiguous runtime output for [tokens, heads, width] query")
    if not 0 <= num_actual_tokens <= query.shape[0] or output.dtype != query.dtype or output.device != query.device:
        raise ValueError("runtime output and active token count must match the query")
    if static_decode:
        if max_query_len != 1 or seq_lens.shape != (query.shape[0],) or slot_mapping.numel() < query.shape[0]:
            raise ValueError("graph decode needs a padded metadata row for every query token")
        # Capture the full batch and page-table capacity. Replays change device metadata in place.
        num_actual_tokens, max_seq_len = query.shape[0], None
    if num_actual_tokens == 0:
        return output.zero_()
    if not isinstance(kv_cache, (tuple, list, torch.Tensor)) or len(kv_cache) != 2:
        raise ValueError("expected one native key and value cache")
    k_cache, v_cache = (view_reserved_kv_page(storage, bits) for storage in kv_cache)
    if (key is None) != (value is None):
        raise ValueError("key and value must be supplied together")
    page_capacity = block_table.shape[1] * k_cache.codes.shape[1]
    if max_seq_len is not None:
        # Bucket the context so growing by one token does not specialize a new kernel.
        if not max_query_len <= max_seq_len <= page_capacity:
            raise ValueError("runtime sequence lengths must fit the page table")
        max_seq_len = min((max_seq_len + 1023) // 1024 * 1024, page_capacity)
    active_query = query[:num_actual_tokens]
    if key is None:
        quantized_query = quantize_token_heads(active_query, bits)
    else:
        quantized_query = quantize_qkv_to_paged(active_query, key[:num_actual_tokens], value[:num_actual_tokens],
                                               slot_mapping[:num_actual_tokens], k_cache, v_cache,
                                               value_head_scales=value_head_scales)
    output_view = output.view(query.shape)
    output_view[num_actual_tokens:].zero_()
    tuned_prefill = max_query_len > 1 and prefill_mode != "direct"
    tuned_decode = max_query_len == 1 and decode_mode == "split512"
    on_npu = query.device.type == "npu"
    fixed_probability = (
        value_head_scales is not None and on_npu and bits == 8 and prefill_mode == "direct"
        and block_table.shape[0] == 1 and num_actual_tokens == max_query_len == 8192
        and (max_seq_len or page_capacity) <= 32768
        and active_query.shape[1:] == (16, 128) and v_cache.codes.shape[1:] == (128, 2, 128)
        and scale == 128 ** -0.5 and torch.npu.get_device_name(query.device) == "Ascend910_9382"
    )
    block_queries = 64 if tuned_prefill else 32
    block_keys = 64
    if on_npu:
        # Amortize paging and Cube workspace transfers over a full KV page.
        wide_prefill = fixed_probability or (
            bits == 8 and not log2 and not tuned_prefill and max_query_len >= 1024
            and query.shape[-1] == v_cache.width == 128 and k_cache.codes.shape[1] == 128
        )
        block_queries, block_keys = (64, 128) if wide_prefill else (16, 32)
    elif tuned_decode:
        block_queries = 16
    low_bit_paged_attention(
        quantized_query, k_cache, v_cache,
        block_table, seq_lens, query_start_loc, max_query_len=max_query_len, max_seq_len=max_seq_len, softmax_scale=scale,
        log2=log2, output_dtype=output.dtype, out=output_view[:num_actual_tokens],
        pv_int8=pv_int8 if fixed_probability else True,
        running_max=running_max and fixed_probability, paired_pv=paired_pv and fixed_probability,
        carry_pv=carry_pv and fixed_probability,
        value_head_scales=value_head_scales if fixed_probability else None,
        block_queries=block_queries, block_keys=block_keys, keys_per_split=512 if tuned_decode else None,
        reuse_value_sums=tuned_prefill,
        stage_active_kv=tuned_prefill and prefill_mode == "staged",
    )
    route = ("fixed_probability", max_seq_len or page_capacity, pv_int8, log2, running_max, paired_pv, carry_pv)
    if fixed_probability and route not in _observed:
        pv_mode = "int8" if pv_int8 else "fp16"
        if carry_pv:
            pv_mode = "bf16_carry"
        logging.getLogger("vllm.flagos_tle_attention").info(
            "FLAGOS_TLE_FIXED_P_PREFILL queries=%d kv_bound=%d pv=%s log2=%d running_max=%d paired_pv=%d carry_pv=%d",
            max_query_len, route[1], pv_mode, log2, running_max, paired_pv, carry_pv,
        )
        _observed.add(route)
    return output


def register():
    global _installed
    choice = os.environ.get("FLAGOS_TLE_ATTENTION_BITS")
    if not choice or _installed:
        return
    if choice not in ("4", "8"):
        raise ValueError("FLAGOS_TLE_ATTENTION_BITS must be 4 or 8")
    if version("vllm-ascend").split("+", 1)[0] != "0.20.2rc1":
        raise RuntimeError("the TLE attention bridge targets vLLM-Ascend 0.20.2rc1")
    bits = int(choice)
    log2 = os.environ.get("FLAGOS_TLE_ATTENTION_LOG2") == "1"
    aclgraph = os.environ.get("FLAGOS_TLE_ATTENTION_ACLGRAPH") == "1"
    prefill_mode = os.environ.get("FLAGOS_TLE_ATTENTION_PREFILL", "direct")
    if prefill_mode not in _PREFILL_MODES:
        raise ValueError("FLAGOS_TLE_ATTENTION_PREFILL must be direct, reused or staged")
    decode_mode = os.environ.get("FLAGOS_TLE_ATTENTION_DECODE", "direct")
    if decode_mode not in _DECODE_MODES:
        raise ValueError("FLAGOS_TLE_ATTENTION_DECODE must be direct or split512")
    value_scale_path = os.environ.get("FLAGOS_TLE_ATTENTION_VALUE_SCALES")
    prefill_pv = os.environ.get("FLAGOS_TLE_ATTENTION_PREFILL_PV", "int8")
    if prefill_pv not in ("int8", "fp16", "fp16_pair", "bf16_carry"):
        raise ValueError("FLAGOS_TLE_ATTENTION_PREFILL_PV must be int8, fp16, fp16_pair or bf16_carry")
    float_pv = prefill_pv != "int8"
    if float_pv and (not value_scale_path or log2):
        raise ValueError("Floating prefill PV requires fixed V scales and floating Softmax")
    value_scale_config = None
    if value_scale_path:
        if bits != 8 or prefill_mode != "direct":
            raise ValueError("fixed value scales require INT8 with direct prefill")
        with open(value_scale_path, encoding="utf-8") as source:
            value_scale_config = json.load(source)

    from vllm.config.compilation import CUDAGraphMode
    from vllm.distributed import get_tensor_model_parallel_rank
    from vllm.forward_context import get_forward_context
    from vllm.logger import init_logger
    from vllm_ascend.attention.attention_v1 import (
        AscendAttentionBackend, AscendAttentionBackendImpl, AscendAttentionMetadataBuilder,
    )

    logger = init_logger("vllm.flagos_tle_attention")
    if not AscendAttentionBackend.forward_includes_kv_cache_update:
        raise RuntimeError("the TLE bridge requires in-forward KV updates")
    stock_impl = AscendAttentionBackend.get_impl_cls
    stock_builder = AscendAttentionBackend.get_builder_cls

    class TLEMetadataBuilder(AscendAttentionMetadataBuilder):
        def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
            result = super().build(common_prefix_len, common_attn_metadata, fast_build)
            batch = common_attn_metadata.num_reqs
            result._flagos_seq_lens = common_attn_metadata.seq_lens[:batch]
            result._flagos_query_offsets = common_attn_metadata.query_start_loc[:batch + 1]
            result._flagos_max_seq_len = common_attn_metadata.max_seq_len
            if aclgraph:
                result._flagos_slots = common_attn_metadata.slot_mapping
            return result

    class TLEAttentionImpl(AscendAttentionBackendImpl):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            config = self.vllm_config
            self.value_head_scales = None
            if aclgraph:
                if (config.model_config.enforce_eager
                        or config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY):
                    raise RuntimeError("FLAGOS_TLE_ATTENTION_ACLGRAPH requires FULL_DECODE_ONLY")
            elif not config.model_config.enforce_eager:
                raise RuntimeError("select --enforce-eager or enable the TLE FULL_DECODE_ONLY bridge")
            if (getattr(config.model_config.hf_config, "model_type", None) != "qwen3_moe"
                    or config.kv_transfer_config is not None or config.speculative_config is not None
                    or self.sliding_window is not None or self.alibi_slopes is not None or self.sinks is not None
                    or self.enable_c8_quant or self.enable_hamming_sparse or self.kv_cache_dtype != "auto"):
                raise RuntimeError("the TLE bridge expects regular Qwen3 MoE causal GQA with native cache allocation")

        @staticmethod
        def update_graph_params(*args, **kwargs):
            # TLE captures the worker's resident metadata buffers and registers no vendor task group.
            if not aclgraph:
                AscendAttentionBackendImpl.update_graph_params(*args, **kwargs)

        def forward(self, layer, query, key, value, kv_cache, attn_metadata,
                    output=None, output_scale=None, output_block_scale=None):
            if output is None or output_scale is not None or output_block_scale is not None:
                raise ValueError("TLE attention requires the native, unquantized output buffer")
            if attn_metadata is None:
                return output.fill_(0)
            if (not attn_metadata.causal or attn_metadata.kvcomp_metadata is not None
                    or layer._k_scale_float != 1.0 or layer._v_scale_float != 1.0):
                raise RuntimeError("unsupported causal metadata or KV scaling for TLE attention")
            if value_scale_config is not None and self.value_head_scales is None:
                rank = str(get_tensor_model_parallel_rank())
                scales = value_scale_config.get(rank, {}).get(layer.layer_name)
                if (not isinstance(scales, list) or len(scales) != self.num_kv_heads
                        or any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0 for x in scales)):
                    raise ValueError(f"expected positive value scales for {layer.layer_name} on TP rank {rank}")
                self.value_head_scales = torch.tensor(scales, dtype=torch.float32, device=query.device)
            max_query_len = attn_metadata.max_query_len or 1
            static_decode = aclgraph and max_query_len == 1
            slots = attn_metadata._flagos_slots if static_decode else attn_metadata.slot_mapping
            result = forward_reserved_paged(
                query, key, value, kv_cache, attn_metadata.block_tables,
                attn_metadata._flagos_seq_lens, attn_metadata._flagos_query_offsets,
                slots, output, num_actual_tokens=attn_metadata.num_actual_tokens,
                max_query_len=max_query_len, max_seq_len=attn_metadata._flagos_max_seq_len,
                scale=self.scale, bits=bits, log2=log2, prefill_mode=prefill_mode, decode_mode=decode_mode,
                static_decode=static_decode,
                value_head_scales=self.value_head_scales, pv_int8=not float_pv, running_max=float_pv,
                paired_pv=prefill_pv in ("fp16_pair", "bf16_carry"), carry_pv=prefill_pv == "bf16_carry",
            )
            capture = bool(static_decode and getattr(get_forward_context(), "capturing", False))
            phase = "prefill" if attn_metadata.num_prefills and not capture else "decode"
            mode = prefill_mode if max_query_len > 1 else decode_mode
            route = (phase, mode, capture)
            if attn_metadata.num_actual_tokens and route not in _observed:
                logger.info("FLAGOS_TLE_ATTENTION phase=%s bits=%d log2=%s mode=%s graph_capture=%d",
                            phase, bits, log2, mode, capture)
                _observed.add(route)
            return result

    def get_impl_cls():
        if stock_impl() is not AscendAttentionBackendImpl:
            raise RuntimeError("TLE attention needs the standard Ascend attention backend")
        return TLEAttentionImpl

    def get_builder_cls():
        if stock_builder() is not AscendAttentionMetadataBuilder:
            raise RuntimeError("TLE attention needs the standard Ascend metadata builder")
        return TLEMetadataBuilder

    AscendAttentionBackend.get_impl_cls = staticmethod(get_impl_cls)
    AscendAttentionBackend.get_builder_cls = staticmethod(get_builder_cls)
    _installed = True
