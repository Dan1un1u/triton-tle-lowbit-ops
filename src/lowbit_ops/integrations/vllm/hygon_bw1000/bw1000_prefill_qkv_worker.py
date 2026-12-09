"""Select batched Q/K/V encoding on the validated BW1000 Prefill shapes."""

from lowbit_ops.backends.hygon_bw1000.prefill_qkv import quantize_prefill_query, write_prefill_kv
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_attention_layout_worker import Audit as LayoutAudit, Worker as LayoutWorker, pipeline


shared = pipeline.shared
_original_query = shared.quantize_token_heads
_original_kv = shared.write_paged_kv


def _quantize_query(query, bits=8):
    if bits == 8 and query.shape == (8192, 32, 128) and pipeline._prefill_feature("prefill_q_encode"):
        result = quantize_prefill_query(query, row_tile=32)
        pipeline._record_feature("prefill_q_encode")
        return result
    return _original_query(query, bits=bits)


def _write_kv(key, value, slots, key_cache, value_cache, *, value_head_scales=None):
    if (value_head_scales is None and key.shape == value.shape == (8192, 4, 128)
            and pipeline._prefill_feature("prefill_kv_encode")):
        write_prefill_kv(key, value, slots, key_cache, value_cache, row_tile=32)
        pipeline._record_feature("prefill_kv_encode")
        return
    _original_kv(key, value, slots, key_cache, value_cache, value_head_scales=value_head_scales)


class Worker(LayoutWorker):
    def load_model(self, *args, **kwargs):
        pipeline._FEATURE_COUNTS.update(prefill_q_encode=192, prefill_kv_encode=192)
        loaded = super().load_model(*args, **kwargs)
        shared.quantize_token_heads = _quantize_query
        shared.write_paged_kv = _write_kv
        return loaded


class Audit(LayoutAudit):
    pass
