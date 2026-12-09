"""Capture BW1000 Decode with packed projections and routed expert GEMV."""

from collections import Counter

import torch

from lowbit_ops.backends.hygon_bw1000 import graph_routing as graph_routing
from lowbit_ops.backends.hygon_bw1000.decode_gemv import packed_decode_gemv


pipeline = graph_routing.pipeline
shared = graph_routing.shared
_dense_original = pipeline._scaled_int8_gemm
_expert_original = shared.indexed_expert_int8_gemm
_capture = Counter()
_dense_shapes = {(5120, 2048): "qkv_gemv", (2048, 4096): "o_gemv"}
_expert_shapes = {(1536, 2048): ("gate_up_gemv", 256, 4), (2048, 768): ("down_gemv", 128, 2)}


def _count(name):
    if shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
        _capture[name] += 1


def _dense(x, w, xs, ws, *, output_dtype, out=None):
    name = _dense_shapes.get(tuple(w.shape))
    if (name and x.shape == (1, w.size(1)) and x.data_ptr() % 4 == w.data_ptr() % 4 == 0
            and all(t.is_contiguous() for t in (x, w, xs, ws))):
        value = packed_decode_gemv(x,w,xs,ws,output_dtype=output_dtype,out=out,
                                    block_n=16,word_tile=256,num_warps=8)
        _count(name)
        return value
    return _dense_original(x,w,xs,ws,output_dtype=output_dtype,out=out)


def _expert(x, w, xs, ws, expert_ids, *, output_dtype):
    config = _expert_shapes.get(tuple(w.shape[-2:]))
    if (config and w.ndim == 3 and x.size(0) in (1, 8) and expert_ids.shape == (8,)
            and x.data_ptr() % 4 == w.data_ptr() % 4 == 0
            and all(t.is_contiguous() for t in (x, w, xs, ws, expert_ids))):
        name, tile, warps = config
        value = packed_decode_gemv(x,w,xs,ws,expert_ids=expert_ids,output_dtype=output_dtype,
                                    block_n=8,word_tile=tile,num_warps=warps)
        _count(name)
        return value
    return _expert_original(x,w,xs,ws,expert_ids,output_dtype=output_dtype)


class Worker(graph_routing.Worker):
    def load_model(self, *args, **kwargs):
        pipeline._scaled_int8_gemm = _dense
        shared.indexed_expert_int8_gemm = _expert
        return super().load_model(*args, **kwargs)


class Audit(graph_routing.Audit):
    def portable_capture(self):
        result = super().portable_capture()
        expected = {
            "qkv_gemv": result["qkv"], "o_gemv": result["o_proj"],
            "gate_up_gemv": result["gate_up"], "down_gemv": result["down"],
        }
        if dict(_capture) != expected:
            raise RuntimeError(f"Unexpected BW1000 GEMV graph coverage {_capture}, expected {expected}")
        return dict(result, packed_gemv=dict(_capture))
