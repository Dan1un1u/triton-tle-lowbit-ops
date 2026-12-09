"""Keep one V cache in matrix-fragment order across BW1000 Prefill and Decode."""

import math
from pathlib import Path

import torch

from lowbit_ops.backends.hygon_bw1000 import graph_decode as graph_decode
from lowbit_ops.backends.hygon_bw1000.matrix_value_decode import load_matrix_value_decode, matrix_value_decode
from lowbit_ops.backends.hygon_bw1000.prefill_qkv import (
    MatrixKeyPages, MatrixValuePages, slot_major_keys, slot_major_values, write_prefill_kv,
)
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_attention_wave_worker import Audit as WaveAudit, Worker as WaveWorker, pipeline
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_decode_page_worker import _direct_decode
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_prefill_qkv_worker import _write_kv
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_profile_worker import ProfilingMixin


_original_views = pipeline.shared._views
_wave = None
_captured = 0
_use_matrix_key = False


def _matrix_views(self, kv_cache):
    key, value = _original_views(self, kv_cache)
    if value.bits == 8 and value.codes.shape[1:] == (64, 4, 128):
        value = MatrixValuePages(value.codes, value.scales, 128, 8, page_strided=True)
        if _use_matrix_key:
            key = MatrixKeyPages(key.codes, key.scales, 128, 8, page_strided=True)
    return key, value


def _write_matrix_cache(key, value, slots, key_cache, value_cache, *, value_head_scales=None):
    if not isinstance(value_cache, MatrixValuePages):
        return _write_kv(key, value, slots, key_cache, value_cache, value_head_scales=value_head_scales)
    if value_head_scales is not None:
        raise ValueError("BW1000 matrix-fragment pages use a dynamic scale for each V token and head")
    prefill = key.shape[0] > 1
    write_prefill_kv(key, value, slots, key_cache, value_cache, row_tile=32 if prefill else 1,
                     num_warps=4 if prefill else 2, value_mmac_layout=True)
    if prefill and pipeline._prefill_feature("prefill_kv_encode"):
        pipeline._record_feature("prefill_kv_encode")


def _matrix_decode(query, key, value, table, lengths, offsets, **options):
    global _captured
    output = options.get("out")
    scale = options.get("softmax_scale")
    keys = options["max_seq_len"]
    if (isinstance(value, MatrixValuePages)
            and options["max_query_len"] == 1 and 32768 <= keys <= 32896
            and query.codes.shape == (1, 32, 128) and table.shape[0] == 1 and lengths.numel() == 1
            and table.dtype == lengths.dtype == torch.int32 and table.stride(-1) == 1
            and offsets.numel() == 2 and options.get("pv_int8") is False
            and scale is not None and math.isclose(scale, 128 ** -.5)
            and output is not None and output.is_contiguous()):
        result = matrix_value_decode(_wave, query, key, value, table, lengths, keys, output)
        if pipeline.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
            _captured += 1
        return result
    if isinstance(value, MatrixValuePages):
        value = slot_major_values(value)
    if isinstance(key, MatrixKeyPages):
        key = slot_major_keys(key)
    return _direct_decode(query, key, value, table, lengths, offsets, **options)


class Worker(WaveWorker):
    matrix_key_pages = False

    def load_model(self, *args, **kwargs):
        global _wave, _use_matrix_key
        _use_matrix_key = self.matrix_key_pages
        library = "libbw1000-attention-decode-packedkv.so" if _use_matrix_key else "libbw1000-attention-decode-packedv.so"
        _wave = load_matrix_value_decode(Path("/work") / library)
        graph_decode._original_launch = _matrix_decode
        pipeline._FEATURE_COUNTS["matrix_value_pages"] = 192
        if _use_matrix_key:
            pipeline._FEATURE_COUNTS["matrix_key_pages"] = 192
        loaded = super().load_model(*args, **kwargs)
        pipeline.shared._views = _matrix_views
        pipeline.shared.write_paged_kv = _write_matrix_cache
        return loaded


class KeyValueWorker(Worker):
    matrix_key_pages = True


class Audit(WaveAudit):
    def portable_capture(self):
        result = super().portable_capture()
        if _captured != result["split_decode_attention"]:
            raise RuntimeError(f"Captured {_captured} Decode paths for the matrix value layout")
        return dict(result, direct_decode_attention=_captured, matrix_value_decode=_captured,
                    matrix_key_decode=_captured if _use_matrix_key else 0)


class ProfileAudit(ProfilingMixin, Audit):
    pass
