"""Capture the verified page-sized Decode split with the frozen BW1000 Prefill recipe."""

import math
import os

import torch

from lowbit_ops.backends.hygon_bw1000 import graph_decode as graph_decode
from lowbit_ops.backends.hygon_bw1000.decode_paged import decode_page_attention
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_attention_wave_worker import Audit as WaveAudit, Worker as WaveWorker, pipeline
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_profile_worker import ProfilingMixin


_original = graph_decode._original_launch
_enable_decode = os.getenv("BW1000_PAGE_DECODE") == "1"
_capture_count = 0


def _direct_decode(q, k, v, table, lengths, offsets, **options):
    global _capture_count
    keys = options["max_seq_len"]
    scale = options.get("softmax_scale")
    out = options.get("out")
    if (options["max_query_len"] != 1 or not 32768 <= keys <= 32896
            or q.codes.shape != (1, 32, 128) or table.shape[0] != 1 or lengths.numel() != 1
            or offsets.numel() != 2 or options.get("pv_int8") is not False
            or scale is None or not math.isclose(scale, 128 ** -0.5) or out is None):
        return _original(q, k, v, table, lengths, offsets, **options)
    result = decode_page_attention(q, k, v, table, lengths, keys, out, block_k=64, split=64,
                                   num_warps=2, merge_columns=32, page_mode=2)
    if pipeline.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
        _capture_count += 1
    return result


class Worker(WaveWorker):
    def load_model(self, *args, **kwargs):
        if _enable_decode:
            graph_decode._original_launch = _direct_decode
        return super().load_model(*args, **kwargs)


class Audit(WaveAudit):
    def portable_capture(self):
        report = super().portable_capture()
        expected = report["split_decode_attention"] if _enable_decode else 0
        if _capture_count != expected:
            raise RuntimeError(f"Captured {_capture_count} direct Decode Attention calls, expected {expected}")
        return dict(report, direct_decode_attention=_capture_count)


class ProfileAudit(ProfilingMixin, Audit):
    pass
