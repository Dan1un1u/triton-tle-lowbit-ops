"""Scoped Prefill P-to-PV layout trial in the verified BW1000 graph pipeline."""

import json
from pathlib import Path

from lowbit_ops.backends.hygon_bw1000 import graph_ffn as graph_ffn
from lowbit_ops.integrations.vllm.hygon_bw1000 import graph_runtime as pipeline
from lowbit_ops.backends.hygon_bw1000.production.verify_attention_lds import ATTENTION, LdsKernel


_original = pipeline._low_bit_paged_attention
_launchers = {}
_keys = frozenset()
_supported_keys = frozenset((8192, 16384, 24576, 32768))


def _prefill(*args, **kwargs):
    keys = kwargs["max_seq_len"]
    if (kwargs["max_query_len"] != 8192 or keys not in _keys
            or kwargs.get("prefill_layout") != "staged"
            or kwargs.get("block_keys") != 64 or kwargs.get("query_head_group") != 8):
        return _original(*args, **kwargs)
    use_direct = pipeline._prefill_feature("p_layout")
    original = ATTENTION._attention
    ATTENTION._attention = _launchers[use_direct]
    try:
        result = _original(*args, **kwargs)
    finally:
        ATTENTION._attention = original
    if use_direct:
        pipeline._record_feature("p_layout")
    return result


class Worker(graph_ffn.Worker):
    def load_model(self, *args, **kwargs):
        global _keys, _original
        _keys = frozenset(json.loads(Path("/work/pv-layout-keys.json").read_text()))
        if not _keys or not _keys <= _supported_keys:
            raise ValueError("BW1000 P layout has to be enabled on validated 8K chunks")
        scratch = Path("/work/attention-layout-ir")
        _launchers[False] = LdsKernel(ATTENTION._attention, None, scratch)
        _launchers[True] = LdsKernel(ATTENTION._attention, "direct-p", scratch)
        pipeline._FEATURE_COUNTS["p_layout"] = 48 * len(_keys)
        loaded = super().load_model(*args, **kwargs)
        _original = pipeline._low_bit_paged_attention
        pipeline._low_bit_paged_attention = _prefill
        return loaded


class Audit(graph_ffn.Audit):
    pass
