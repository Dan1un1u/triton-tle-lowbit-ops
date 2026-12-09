"""BW1000-specific candidates layered over the measured shared-kernel worker."""

from collections import Counter
from functools import cache
import json
import os
from pathlib import Path

import torch

from . import portable_runtime as shared
from lowbit_ops.backends.hygon_bw1000.gemm import scaled_projection
from lowbit_ops.backends.hygon_bw1000.row_quant import encode_o_projection
from lowbit_ops.backends.hygon_bw1000.swiglu import swiglu_768


_quantize_rows = shared.quantize_rows
_low_bit_paged_attention = shared.low_bit_paged_attention
_scaled_int8_gemm = shared.scaled_int8_gemm
_swiglu_int8 = shared.swiglu_int8
_attention = shared._attention
_update = shared._update

_fused_decode_o = os.getenv("BW1000_FUSED_DECODE_O") == "1"
_o_quant_warps = int(os.getenv("BW1000_O_QUANT_WARPS", "4"))
_prefill_recipe = None
_recipe_dispatch = Counter()
_feature_dispatch = Counter()
_o_capture_calls = 0
_record_inputs = False
_raw_q = None
_raw_kv = []
_raw_gate_up = None
_FEATURE_COUNTS = {"projection": 384, "o_quant": 192, "swiglu": 192}
_ATTENTION_TUNING = {"block_queries", "block_keys", "query_head_group", "num_stages", "num_warps",
                     "prefill_layout", "prefill_value_tiled", "prefill_split_causal", "prefill_block_io"}


def _prefill_feature(name):
    return _prefill_recipe is not None and name in _prefill_recipe.get("features", ())


def _record_feature(name):
    if shared._RECORD_PREFILL:
        _feature_dispatch[name] += 1


def _o_input_quantization(value):
    global _o_capture_calls
    if _fused_decode_o and value.shape == (1, 4096):
        result = encode_o_projection(value, num_warps=_o_quant_warps)
        if shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
            _o_capture_calls += 1
        return result
    if _prefill_feature("o_quant") and value.shape == (8192, 4096):
        _record_feature("o_quant")
        return encode_o_projection(value)
    return _quantize_rows(value)


def _projection(activation, weight, activation_scale, weight_scale, *, output_dtype, out=None):
    if _prefill_feature("projection") and activation.shape[0] == 8192:
        _record_feature("projection")
        return scaled_projection(activation, weight, activation_scale, weight_scale,
                                 output_dtype=output_dtype, out=out)
    return _scaled_int8_gemm(activation, weight, activation_scale, weight_scale,
                             output_dtype=output_dtype, out=out)


def _expert_swiglu(gate_up):
    global _raw_gate_up
    if gate_up.shape == (65536, 1536):
        if _record_inputs and shared._PREFILL["swiglu"] == 191:
            _raw_gate_up = gate_up.detach().clone()
        if _prefill_feature("swiglu"):
            _record_feature("swiglu")
            return swiglu_768(gate_up, row_tile=16, num_warps=4, quantize=True, reciprocal_scale=True)
    return _swiglu_int8(gate_up)

def _dispatch_prefill(*args, **kwargs):
    if _prefill_recipe is not None and kwargs["max_query_len"] == 8192:
        keys = kwargs["max_seq_len"]
        kwargs.update(_prefill_recipe.get("default", {}))
        kwargs.update(_prefill_recipe.get(str(keys), {}))
        if shared._RECORD_PREFILL:
            _recipe_dispatch[keys] += 1
    return _low_bit_paged_attention(*args, **kwargs)


def _capture_layer(layer):
    return getattr(layer, "layer_name", "").endswith("layers.47.self_attn.attn")


def _observe_attention(self, layer, query, key, value, kv_cache, attn_metadata,
                       output=None, output_scale=None, output_block_scale=None):
    global _raw_q
    if (_record_inputs and _capture_layer(layer) and attn_metadata is not None
            and attn_metadata.max_query_len == 8192 and attn_metadata.max_seq_len == 32768):
        _raw_q = query[:8192].detach().clone()
    return _attention(self, layer, query, key, value, kv_cache, attn_metadata,
                      output=output, output_scale=output_scale, output_block_scale=output_block_scale)


def _observe_kv_update(self, layer, key, value, kv_cache, slot_mapping):
    if _record_inputs and _capture_layer(layer) and slot_mapping.numel() == 8192:
        _raw_kv.append((key[:8192].detach().clone(), value[:8192].detach().clone()))
    return _update(self, layer, key, value, kv_cache, slot_mapping)


@cache
def install_candidates():
    shared.quantize_rows = _o_input_quantization
    shared.scaled_int8_gemm = _projection
    shared.swiglu_int8 = _expert_swiglu
    shared.low_bit_paged_attention = _dispatch_prefill
    shared._attention = _observe_attention
    shared._update = _observe_kv_update


class Worker(shared.PortableWorker):
    def load_model(self, *args, **kwargs):
        install_candidates()
        return super().load_model(*args, **kwargs)


class Audit(shared.PortableAudit):
    def portable_capture(self):
        result = super().portable_capture()
        if _fused_decode_o and _o_capture_calls != result["o_proj"]:
            raise RuntimeError(f"Decode O fusion calls {_o_capture_calls}, shared capture {result['o_proj']}")
        if not _fused_decode_o and _o_capture_calls:
            raise RuntimeError(f"Unexpected Decode O fusion calls {_o_capture_calls}")
        return dict(result, fused_decode_o=_o_capture_calls)

    def configure_prefill_recipe(self, recipe):
        global _prefill_recipe
        if recipe is not None:
            if set(recipe.get("features", ())) - set(_FEATURE_COUNTS):
                raise ValueError("Unknown BW1000 Prefill feature")
            for key, tuning in recipe.items():
                if key == "features":
                    continue
                if key not in ("default", "8192", "16384", "24576", "32768"):
                    raise ValueError(f"Unknown BW1000 Prefill shape {key}")
                if set(tuning) - _ATTENTION_TUNING or tuning.get("prefill_layout", "default") not in ("default", "staged"):
                    raise ValueError("BW1000 recipe must keep INT8 QK, floating Softmax and FP16 PV")
        _prefill_recipe = recipe
        return recipe

    def begin_native_request(self):
        _recipe_dispatch.clear()
        _feature_dispatch.clear()
        return super().begin_native_request()

    def finish_native_request(self):
        result = super().finish_native_request()
        expected = result["attention_kv_lengths"] if _prefill_recipe else {}
        if dict(_recipe_dispatch) != expected:
            raise RuntimeError(f"Unexpected Prefill recipe dispatch {_recipe_dispatch}, expected {expected}")
        expected_features = {feature: count for feature, count in _FEATURE_COUNTS.items()
                             if _prefill_feature(feature)}
        if dict(_feature_dispatch) != expected_features:
            raise RuntimeError(f"Unexpected projection/SwiGLU dispatch {_feature_dispatch}, expected {expected_features}")
        return dict(result, prefill_recipe_dispatch=dict(_recipe_dispatch), feature_dispatch=dict(_feature_dispatch))

    def begin_attention_input_replay(self):
        global _record_inputs, _raw_q, _raw_gate_up
        _raw_q = None
        _raw_gate_up = None
        _raw_kv.clear()
        _record_inputs = True
        return True

    def save_attention_input_replay(self):
        global _record_inputs, _raw_q, _raw_gate_up
        _record_inputs = False
        if _raw_q is None or len(_raw_kv) != 4:
            raise RuntimeError(f"Last-layer capture incomplete: query={_raw_q is not None}, chunks={len(_raw_kv)}")
        key, value = (torch.cat([kv[i] for kv in _raw_kv], dim=0).cpu() for i in (0, 1))
        q = _raw_q.cpu()
        if [list(x.shape) for x in (q, key, value)] != [[8192, 32, 128], [32768, 4, 128], [32768, 4, 128]]:
            raise RuntimeError("Unexpected Qwen3 TP1 Attention input layout")
        path = Path("/work/pipeline-attention-layer47.pt")
        torch.save(dict(qkv=(q, key, value), layer=47, chunk=3), path)
        gate_path = path.with_name("pipeline-swiglu-layer47.pt")
        if _raw_gate_up is not None:
            torch.save(_raw_gate_up.cpu(), gate_path)
        _raw_kv.clear()
        _raw_q = None
        _raw_gate_up = None
        return json.dumps(dict(path=str(path), sizes=[list(x.shape) for x in (q, key, value)],
                               swiglu=str(gate_path) if gate_path.is_file() else None))
