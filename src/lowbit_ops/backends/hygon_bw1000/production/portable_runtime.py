"""Use the existing shared kernels inside the Hygon vLLM 0.18.1 W8A8 graph."""

from collections import Counter
from functools import cache, wraps

import torch
from vllm_hcu.v1.worker import HcuGPUWorker

from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_official_aiter_graph import AuditWorker
from lowbit_ops.ops.rmsnorm.kernels import rmsnorm_bf16, rmsnorm_heads_bf16
from lowbit_ops.ops.swiglu import swiglu_int8
from lowbit_ops.ops.gemm.kernels import expert_row_tiles, grouped_int8_gemm, indexed_expert_int8_gemm, scaled_int8_gemm
from lowbit_ops.ops.attention.kernels import low_bit_paged_attention
from lowbit_ops.ops.attention.cache import quantize_token_heads, view_reserved_kv_page, write_paged_kv
from lowbit_ops.quantization.tensors import quantize_rows


_NORM_CODES = {}
_CAPTURE = Counter()
_PREFILL = Counter()
_PREFILL_LENGTHS = Counter()
_RECORD_PREFILL = False
_COUNT_CAPTURE = True
_LAYER_COUNTS = {
    "qkv": 48,
    "o_proj": 48,
    "gate_up": 48,
    "down": 48,
    "swiglu": 48,
    "attention_online_softmax": 48,
    "kv_write": 48,
    "rmsnorm_int8": 96,
    "rmsnorm_heads": 96,
    "rmsnorm_final": 1,
}
_EXPERT_TILE = (64, 64, 64)
_PAGE = 64


def _count(op, rows):
    if _RECORD_PREFILL and rows > 1:
        _PREFILL[op] += 1
    elif _COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
        _CAPTURE[op] += 1


def _take_codes(value):
    result = _NORM_CODES.pop(value.data_ptr(), None)
    if result is None:
        raise RuntimeError("The shared RMSNorm codes did not reach a W8A8 consumer")
    return result


def _norm(self, value, residual=None):
    eps = self.variance_epsilon
    quantize = getattr(self, "_flagos_w8a8_output", False)
    if not quantize and residual is None and value.ndim == 3 and value.shape[-1] == 128:
        result = rmsnorm_heads_bf16(value, self.weight, eps)
        _count("rmsnorm_heads", value.shape[0])
        return result

    out, next_residual, encoded = rmsnorm_bf16(value, self.weight, eps, residual=residual, quantize=quantize)
    if encoded is not None:
        _NORM_CODES[out.data_ptr()] = encoded
    name = "rmsnorm_int8" if quantize else "rmsnorm_heads" if value.shape[-1] == 128 else "rmsnorm_final"
    _count(name, value.shape[0])
    return out if residual is None else (out, next_residual)


def _prepare_dense(self, layer):
    expected = (5120, 2048) if layer.prefix.endswith(".qkv_proj") else (2048, 4096)
    assert layer.weight.dtype == torch.int8 and layer.weight.shape == expected, (layer.prefix, layer.weight.shape)
    assert layer.weight_scale.numel() == expected[0] and layer.input_scale is None
    layer._flagos_weight_scale = layer.weight_scale.detach().float().reshape(-1).contiguous()


def _dense(self, layer, x, bias=None, x_and_scale_quanted=None):
    if bias is not None:
        raise ValueError("Qwen3 W8A8 QKV/O do not use a bias")
    if layer.prefix.endswith(".qkv_proj"):
        codes, scale = _take_codes(x)
        name = "qkv"
    elif layer.prefix.endswith(".o_proj"):
        # Use the same per-row absmax and nearest-even rule as the other shared paths.
        flat = x.reshape(-1, x.shape[-1])
        encoded = quantize_rows(flat)
        codes, scale = encoded.codes, encoded.scales
        name = "o_proj"
    else:
        raise ValueError(f"Unexpected quantized linear layer {layer.prefix}")
    result = scaled_int8_gemm(codes, layer.weight, scale, layer._flagos_weight_scale, output_dtype=x.dtype)
    _count(name, codes.shape[0])
    return result.view(*x.shape[:-1], layer.weight.shape[0])


def _prepare_moe(self, layer):
    # Before Marlin interleaving, the checkpoint uses the shared [E,N,K] layout.
    assert layer.w13_weight.shape == (128, 1536, 2048)
    assert layer.w2_weight.shape == (128, 2048, 768)
    assert layer.w13_weight.dtype == layer.w2_weight.dtype == torch.int8
    assert not self.static_input_scales and not self.use_deepep


def _moe(self, layer, x, topk_weights, topk_ids, shared_experts_input=None, use_nn_moe=False,
         i_q=None, i_s=None, shared_output=None, routed_scaling_factor=1.0):
    if layer.expert_map is not None or layer.apply_router_weight_on_input or shared_output is not None:
        raise RuntimeError("This run requires one HCU, local experts and post-Down routing weights")
    codes, scales = _take_codes(x)
    rows, top_k = topk_ids.shape
    ids = topk_ids.reshape(-1).to(torch.int32).contiguous()
    if rows == 1:
        gates = indexed_expert_int8_gemm(
            codes, layer.w13_weight, scales, layer.w13_weight_scale, ids, output_dtype=x.dtype,
        )
        h, hs = swiglu_int8(gates)
        down = indexed_expert_int8_gemm(
            h, layer.w2_weight, hs, layer.w2_weight_scale, ids, output_dtype=x.dtype,
        )
    else:
        order = ids.argsort()
        sorted_ids = ids.index_select(0, order)
        boundaries = torch.arange(layer.global_num_experts + 1, device=x.device, dtype=ids.dtype)
        offsets = torch.searchsorted(sorted_ids, boundaries, out_int32=True)
        counts = offsets.diff()
        tiles = expert_row_tiles(counts, block_m=_EXPERT_TILE[0])
        token_rows = order // top_k
        gates = grouped_int8_gemm(
            codes.index_select(0, token_rows), layer.w13_weight, scales.index_select(0, token_rows),
            layer.w13_weight_scale, tiles, output_dtype=x.dtype, block_shape=_EXPERT_TILE, num_stages=1,
        )
        h, hs = swiglu_int8(gates)
        grouped = grouped_int8_gemm(
            h, layer.w2_weight, hs, layer.w2_weight_scale, tiles,
            output_dtype=x.dtype, block_shape=_EXPERT_TILE, num_stages=1,
        )
        down = torch.empty_like(grouped).index_copy_(0, order, grouped)

    for name in ("gate_up", "swiglu", "down"):
        _count(name, rows)
    combined = (down.view(rows, top_k, -1).float() * topk_weights.float()[..., None]).sum(dim=1)
    return (combined * (routed_scaling_factor if routed_scaling_factor is not None else 1.0)).to(x.dtype)


def _views(self, kv_cache):
    planes = kv_cache if isinstance(kv_cache, tuple) else kv_cache.unbind(0)
    cache_width = _PAGE * self.num_kv_heads * self.head_size
    result = []
    for plane in planes:
        if plane.ndim != 4 or plane.stride(0) != cache_width:
            raise RuntimeError(f"Unsupported Hygon physical page: {plane.shape}, {plane.stride()}")
        # HcuFlash uses a different logical order for K and V. Their storage
        # slices have the same full page byte span, which the shared writer owns.
        storage = plane.as_strided(
            (plane.shape[0], _PAGE, self.num_kv_heads, self.head_size),
            (cache_width, self.num_kv_heads * self.head_size, self.head_size, 1),
        )
        result.append(view_reserved_kv_page(storage, 8))
    return tuple(result)


def _update(self, layer, key, value, kv_cache, slot_mapping):
    pc, pv = _views(self, kv_cache)
    rows = slot_mapping.numel()
    write_paged_kv(key[:rows], value[:rows], slot_mapping.reshape(-1), pc, pv)
    _count("kv_write", rows)


def _attention(self, layer, query, key, value, kv_cache, attn_metadata, output=None,
               output_scale=None, output_block_scale=None):
    if attn_metadata is None:
        return output.zero_()
    if output_scale is not None or output_block_scale is not None:
        raise RuntimeError("The shared Attention writes floating output")
    pc, pv = _views(self, kv_cache)
    rows = attn_metadata.num_actual_tokens
    q = quantize_token_heads(query[:rows])
    is_decode = attn_metadata.max_query_len == 1
    table = attn_metadata.block_table
    keys = min(32896, table.shape[1] * _PAGE) if is_decode else attn_metadata.max_seq_len
    low_bit_paged_attention(
        q, pc, pv, table, attn_metadata.seq_lens, attn_metadata.query_start_loc,
        max_query_len=attn_metadata.max_query_len, max_seq_len=keys,
        softmax_scale=self.scale, pv_int8=False, block_queries=32, block_keys=64,
        keys_per_split=1024 if is_decode else None, num_stages=1, use_tuned_tile=False,
        output_dtype=query.dtype, out=output[:rows].view(q.codes.shape),
    )
    _count("attention_online_softmax", rows)
    if _RECORD_PREFILL and rows > 1:
        _PREFILL_LENGTHS[keys] += 1
    return output


@cache
def install():
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )
    from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer
    from vllm_hcu.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe_marlin import (
        CompressedTensorsW8A8Int8MarlinMoEMethod,
    )
    from vllm_hcu.v1.attention.backends.flash_attn import FlashAttentionImpl

    original_init = Qwen3MoeDecoderLayer.__init__

    @wraps(original_init)
    def init_layer(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.input_layernorm._flagos_w8a8_output = True
        self.post_attention_layernorm._flagos_w8a8_output = True

    Qwen3MoeDecoderLayer.__init__ = init_layer
    RMSNorm.forward = _norm
    CompressedTensorsW8A8Int8.process_weights_after_loading = _prepare_dense
    CompressedTensorsW8A8Int8.apply_weights = _dense
    CompressedTensorsW8A8Int8MarlinMoEMethod.process_weights_after_loading = _prepare_moe
    CompressedTensorsW8A8Int8MarlinMoEMethod.apply = _moe
    FlashAttentionImpl.do_kv_cache_update = _update
    FlashAttentionImpl.forward = _attention


class PortableWorker(HcuGPUWorker):
    def load_model(self, *args, **kwargs):
        install()
        return super().load_model(*args, **kwargs)


class PortableAudit(AuditWorker):
    def portable_capture(self):
        global _COUNT_CAPTURE
        _COUNT_CAPTURE = False
        if _NORM_CODES:
            raise RuntimeError("Unconsumed RMSNorm data after graph capture")
        if any(_CAPTURE[k] < v for k, v in _LAYER_COUNTS.items()):
            raise RuntimeError(f"Incomplete portable decode capture: {_CAPTURE}")
        return dict(_CAPTURE)

    def begin_native_request(self):
        global _RECORD_PREFILL
        _RECORD_PREFILL = True
        _PREFILL.clear()
        _PREFILL_LENGTHS.clear()
        return super().begin_native_request()

    def finish_native_request(self):
        global _RECORD_PREFILL
        _RECORD_PREFILL = False
        expected = {k: v * 4 for k, v in _LAYER_COUNTS.items()}
        if _NORM_CODES or dict(_PREFILL) != expected:
            raise RuntimeError(f"Incomplete portable prefill dispatch: {_PREFILL}")
        if dict(_PREFILL_LENGTHS) != {8192:48, 16384:48, 24576:48, 32768:48}:
            raise RuntimeError(f"Unexpected Attention prefill shapes: {_PREFILL_LENGTHS}")
        return dict(**super().finish_native_request(), portable_prefill=dict(_PREFILL),
                    attention_kv_lengths=dict(_PREFILL_LENGTHS))
