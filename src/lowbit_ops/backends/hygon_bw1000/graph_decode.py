"""Use 256-key splits for the BW1000 batch-one long Decode graph."""

import torch

from lowbit_ops.integrations.vllm.hygon_bw1000 import graph_runtime as pipeline


_original_launch = pipeline._low_bit_paged_attention
_capture_calls = 0


def _split_decode(*args, **kwargs):
    global _capture_calls
    if kwargs["max_query_len"] == 1 and 32768 <= kwargs["max_seq_len"] <= 32896:
        kwargs.update(block_queries=16, block_keys=64, keys_per_split=256, num_warps=2)
        if pipeline.shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
            _capture_calls += 1
    return _original_launch(*args, **kwargs)


class Worker(pipeline.Worker):
    def load_model(self, *args, **kwargs):
        pipeline._low_bit_paged_attention = _split_decode
        return super().load_model(*args, **kwargs)


class Audit(pipeline.Audit):
    def portable_capture(self):
        result = super().portable_capture()
        if _capture_calls != result["attention_online_softmax"]:
            raise RuntimeError(f"Only {_capture_calls} Attention layers used the new Decode split")
        return dict(result, split_decode_attention=_capture_calls)
