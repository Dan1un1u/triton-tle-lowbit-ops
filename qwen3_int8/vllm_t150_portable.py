"""Connect the common low-bit operators to the complete Qwen3 vLLM graph."""

from collections import Counter
from functools import cache, wraps

import torch

from portable.rmsnorm import rmsnorm_bf16
from portable.swiglu import swiglu_int8
from quant_attention.attention import low_bit_paged_attention
from quant_attention.cache import quantize_token_heads, view_reserved_kv_page, write_paged_kv
from qwen3_int8.int8_gemm import expert_row_tiles, grouped_int8_gemm, scaled_int8_gemm


_norm_outputs = {}
_capture_counts = Counter()
_prefill_counts = Counter()
_initializing = True
_check_prefill = False
_coverage_checked = False


def begin_request():
    global _initializing, _check_prefill
    _initializing = False
    _check_prefill = not _coverage_checked
    if _norm_outputs:
        raise RuntimeError("a fused RMSNorm result did not reach its quantized consumer")


def _count(op, rows):
    if _check_prefill and rows > 1:
        _prefill_counts[op] += 1
    elif _initializing and torch.cuda.is_current_stream_capturing():
        _capture_counts[op] += 1


def finish_request():
    global _check_prefill, _coverage_checked
    if not _check_prefill:
        return None
    _check_prefill = False
    per_step = dict(qkv=48, o_proj=48, gate_up=48, down=48, swiglu=48,
                    attention_softmax=48, kv_write=48, rmsnorm_int8=96, rmsnorm_bf16=97)
    expected = {name: 4 * count for name, count in per_step.items()}
    if dict(_prefill_counts) != expected or any(_capture_counts[k] < v for k, v in per_step.items()):
        raise RuntimeError(f"incomplete portable dispatch: prefill={_prefill_counts}, capture={_capture_counts}")
    if _norm_outputs:
        raise RuntimeError("a fused RMSNorm result did not reach its quantized consumer")
    _coverage_checked = True
    return {"prefill": dict(_prefill_counts), "decode_capture": dict(_capture_counts)}


def _take_norm(x):
    encoded = _norm_outputs.pop(x.data_ptr(), None)
    if encoded is None:
        raise RuntimeError("the portable projection did not receive the fused RMSNorm codes")
    return encoded


def dense(layer, x, weight, weight_scale, bias, vendor_quantize):
    value = x.reshape(-1, x.shape[-1]).contiguous()
    if layer.prefix.endswith(".qkv_proj"):
        codes, scales = _take_norm(x)
        _count("qkv", value.size(0))
    elif layer.prefix.endswith(".o_proj"):
        codes = torch.empty_like(value, dtype=torch.int8)
        scales = torch.empty((value.size(0), 1), device=value.device, dtype=torch.float32)
        vendor_quantize(codes, value, scales)
        _count("o_proj", value.size(0))
    else:
        raise ValueError(f"unexpected W8A8 linear in the Qwen3 graph: {layer.prefix}")
    if bias is not None:
        raise ValueError("Qwen3-30B-A3B projections should have no bias")
    result = scaled_int8_gemm(codes, weight, scales, weight_scale, output_dtype=x.dtype)
    return result.view(*x.shape[:-1], weight.size(0))


def moe(layer, x, topk_weights, topk_ids, ixf):
    ids = topk_ids.to(torch.int32).contiguous()
    src_dst, dst_src, sizes, _ = ixf.moe_compute_token_index(ids, layer.global_num_experts)
    rows = x.size(0)
    if rows == 1:
        block_shape, num_stages = (16, 128, 128), 1
    elif rows >= 8192:
        block_shape, num_stages = (128, 128, 128), 1
    else:
        block_shape, num_stages = (32, 32, 64), None
    offsets = expert_row_tiles(sizes, block_m=block_shape[0])
    codes, scales = _take_norm(x)
    token = dst_src.reshape(-1).long() // ids.size(1)
    codes = codes.index_select(0, token)
    scales = scales.index_select(0, token)
    _count("gate_up", rows)
    gates = grouped_int8_gemm(codes, layer.w13_weight, scales, layer.w13_weight_scale,
                             offsets, output_dtype=x.dtype, block_shape=block_shape, num_stages=num_stages)
    _count("swiglu", rows)
    codes, scales = swiglu_int8(gates)
    _count("down", rows)
    down = grouped_int8_gemm(codes, layer.w2_weight, scales, layer.w2_weight_scale,
                            offsets, output_dtype=x.dtype, block_shape=block_shape, num_stages=num_stages)
    down = down.index_select(0, src_dst.reshape(-1).long())
    return ixf.moe_output_reduce_sum(
        input=down.view(rows, ids.size(1), -1), topk_weight=topk_weights, scaling_factor=1.0,
    )


@cache
def install(prefill_tile="32x64"):
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend, TritonAttentionImpl

    block_q, block_k = map(int, prefill_tile.split("x"))
    if block_q not in (16, 32, 64, 128, 256) or block_k not in (32, 64, 128):
        raise ValueError(f"unsupported TianGai Attention tile {prefill_tile}")

    original_init = Qwen3MoeDecoderLayer.__init__

    @wraps(original_init)
    def init_layer(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.input_layernorm.flagos_quantize = True
        self.post_attention_layernorm.flagos_quantize = True

    def norm(self, x, residual=None):
        if self.variance_size_override is not None:
            raise ValueError("the portable Qwen3 path uses the full RMSNorm width")
        quantize = getattr(self, "flagos_quantize", False)
        out, next_residual, encoded = rmsnorm_bf16(
            x, self.weight, self.variance_epsilon, residual=residual, quantize=quantize,
        )
        _count("rmsnorm_int8" if quantize else "rmsnorm_bf16", x.size(0))
        if encoded is not None:
            _norm_outputs[out.data_ptr()] = encoded
        return out if residual is None else (out, next_residual)

    def cache_order(include_num_layers_dimension=False):
        # Store separate contiguous K/V planes. Each BF16-sized page reserves
        # space for signed INT8 rows and FP32 per-head scales.
        return (0, 2, 1, 3, 4, 5) if include_num_layers_dimension else (1, 0, 2, 3, 4)

    cache_views = {}

    def views(kv_cache):
        key = (kv_cache.data_ptr(), kv_cache.shape, kv_cache.stride(), kv_cache.dtype)
        if key not in cache_views:
            cache_views[key] = tuple(view_reserved_kv_page(plane, bits=8) for plane in kv_cache.unbind(1))
        return cache_views[key]

    def update(self, layer, key, value, kv_cache, slot_mapping):
        k_cache, v_cache = views(kv_cache)
        _count("kv_write", key.size(0))
        write_paged_kv(key, value, slot_mapping, k_cache, v_cache)

    def attention(self, layer, query, key, value, kv_cache, attn_metadata, output,
                  output_scale=None, output_block_scale=None):
        if attn_metadata is None:
            return output.zero_()
        if (attn_metadata.use_cascade or attn_metadata.causal is not True
                or self.sliding_window != (-1, -1) or self.alibi_slopes is not None or self.sinks is not None
                or output_scale is not None or output_block_scale is not None):
            raise ValueError("the portable benchmark requires plain causal paged Attention")
        meta = attn_metadata
        n = meta.num_actual_tokens
        k_cache, v_cache = views(kv_cache)
        decode = meta.max_query_len == 1
        max_context = meta.block_table.size(1) * k_cache.codes.size(1) if decode else meta.max_seq_len
        if decode and max_context >= 32768:
            tile = dict(block_queries=16, block_keys=64, keys_per_split=256, num_warps=2, num_stages=1)
        elif decode:
            tile = dict(block_queries=32, block_keys=64)
        else:
            tile = dict(block_queries=block_q, block_keys=block_k)
            if block_q == 256:
                tile.update(num_warps=8, num_stages=1, transpose_value_pages=True)
                if (block_k == 128 and meta.max_query_len == 8192 and k_cache.codes.shape[1] == 128
                        and query.shape[1] == 8 * k_cache.codes.shape[2] and k_cache.width == v_cache.width == 128):
                    tile.update(query_head_group=8, keys_per_split=8192)
        _count("attention_softmax", n)
        low_bit_paged_attention(
            quantize_token_heads(query[:n], bits=8), k_cache, v_cache,
            meta.block_table, meta.seq_lens, meta.query_start_loc, max_query_len=meta.max_query_len,
            max_seq_len=max_context, softmax_scale=self.scale, pv_int8=False,
            log2=False, output_dtype=output.dtype, out=output[:n], **tile,
        )
        return output

    Qwen3MoeDecoderLayer.__init__ = init_layer
    RMSNorm.forward = norm
    TritonAttentionBackend.get_kv_cache_stride_order = staticmethod(cache_order)
    TritonAttentionImpl.do_kv_cache_update = update
    TritonAttentionImpl.forward = attention
