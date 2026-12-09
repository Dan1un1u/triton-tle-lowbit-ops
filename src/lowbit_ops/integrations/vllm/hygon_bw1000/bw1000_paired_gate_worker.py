"""Use one Gate/Up weight layout in Prefill and the Decode graph."""

import math

import torch

from lowbit_ops.backends.hygon_bw1000 import graph_gemv as graph_gemv
from lowbit_ops.backends.hygon_bw1000 import graph_routing as graph_routing
from lowbit_ops.backends.hygon_bw1000.decode_gemv import packed_decode_gemv
from lowbit_ops.backends.hygon_bw1000.prefill_moe import fused_gate_swiglu, gate_weight_column_order
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_norm_rope_worker import Audit as NormAudit, Worker as NormWorker
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_profile_worker import ProfilingMixin
from lowbit_ops.backends.hygon_bw1000.production.gate_pair_probe import reference


pipeline = graph_routing.pipeline
shared = graph_routing.shared
_layers = 0
_captured = 0
_verify = False
_correctness = []


def _logical_weights(w, ws):
    if getattr(w, "_bw1000_paired_columns", False):
        return gate_weight_column_order(w, packed=False), gate_weight_column_order(ws, packed=False)
    return w, ws


def _verify_gate(x, w, xs, ws, counts, order, result, launch_options):
    control_codes, control_scale = fused_gate_swiglu(
        x, w, xs, ws, counts, paired_weight=True, **launch_options,
    )
    codes, scale = result
    if not (torch.equal(codes, control_codes) and torch.equal(scale, control_scale)):
        raise RuntimeError("Paired Gate/Up changed INT8 codes or scales on real Prefill input")
    positions = torch.linspace(0, order.numel() - 1, 256, device=x.device).long()
    experts = torch.searchsorted(counts.cumsum(0), torch.arange(order.numel(), device=x.device), right=True)
    logical_w, logical_ws = _logical_weights(w, ws)
    expected = reference(x, logical_w, xs, logical_ws.view(128, 1536), order, experts, positions)
    actual = codes[positions].float() * scale[positions, None]
    ref_norm = expected.norm().item()
    error = (actual - expected).norm().item() / (ref_norm if ref_norm else 1.0)
    if not math.isfinite(error) or error >= 0.01:
        raise RuntimeError(f"Real Prefill Gate/Up PyTorch relative L2 is {error}")
    _correctness.append({"codes_and_scales_bitwise": True, "expert_rows": order.numel(),
                         "compared_codes": codes.numel(), "pytorch_rows": positions.numel(),
                         "pytorch_relative_l2": error})


def _gate(x, w, xs, ws, counts, **options):
    packed = getattr(w, "_bw1000_paired_columns", False)
    enabled = packed and pipeline._prefill_feature("paired_gate_up")
    out = fused_gate_swiglu(x, w, xs, ws, counts, paired_weight=packed, paired_dot=enabled, **options)
    if enabled:
        pipeline._record_feature("paired_gate_up")
        if _verify and getattr(w, "_bw1000_validate_gate", False):
            _verify_gate(x, w, xs, ws, counts, options["route_order"], out, options)
    return out


class Worker(NormWorker):
    def load_model(self, *args, **kwargs):
        global _layers, _captured
        result = super().load_model(*args, **kwargs)
        eligible = [(name, layer) for name, layer in self.model_runner.model.named_modules()
                    if getattr(layer, "w13_weight", None) is not None]
        if len(eligible) != 48 or any(
            layer.w13_weight.shape != (128, 1536, 2048)
            or layer.w13_weight.dtype != torch.int8 or layer.w13_weight_scale.numel() != 128 * 1536
            or layer.w13_weight_scale.dtype != torch.float32
            for _, layer in eligible
        ):
            raise RuntimeError("The paired Gate/Up recipe expects 48 TP1 Qwen3 W8A8 expert layers")
        with torch.no_grad():
            for name, layer in eligible:
                w, s = layer.w13_weight, layer.w13_weight_scale
                w.copy_(gate_weight_column_order(w, packed=True))
                s.copy_(gate_weight_column_order(s, packed=True))
                w._bw1000_paired_columns = True
                w._bw1000_validate_gate = name.endswith("layers.47.mlp.experts")
        _layers, _captured = len(eligible), 0
        unpaired_gemv = shared.indexed_expert_int8_gemm
        unpaired_grouped = shared.grouped_int8_gemm

        def indexed(x, w, xs, ws, expert_ids, *, output_dtype):
            global _captured
            if getattr(w, "_bw1000_paired_columns", False):
                if (x.shape in ((1, 2048), (8, 2048)) and expert_ids.shape == (8,)
                        and all(t.is_contiguous() for t in (x, w, xs, ws, expert_ids))):
                    value = packed_decode_gemv(
                        x, w, xs, ws, expert_ids=expert_ids, output_dtype=output_dtype,
                        block_n=8, word_tile=256, num_warps=4, paired_gate_columns=128,
                    )
                    graph_gemv._count("gate_up_gemv")
                    if shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
                        _captured += 1
                    return value
                w, ws = _logical_weights(w, ws)
            return unpaired_gemv(x, w, xs, ws, expert_ids, output_dtype=output_dtype)

        def grouped(x, w, xs, ws, tiles, **options):
            w, ws = _logical_weights(w, ws)
            return unpaired_grouped(x, w, xs, ws, tiles, **options)

        shared.indexed_expert_int8_gemm = indexed
        shared.grouped_int8_gemm = grouped
        graph_routing.fused_gate_swiglu = _gate
        pipeline._FEATURE_COUNTS["paired_gate_up"] = 192
        return result


class Audit(NormAudit):
    def portable_capture(self):
        result = super().portable_capture()
        if _captured != _layers or _layers != result["packed_gemv"]["gate_up_gemv"]:
            raise RuntimeError(f"Paired Gate/Up captures {_captured} for {_layers} packed layers")
        return dict(result, paired_gate_up_decode=_captured, paired_gate_up_layers=_layers)

    def begin_gate_pair_validation(self):
        global _verify
        _correctness.clear()
        _verify = True
        return True

    def finish_gate_pair_validation(self):
        global _verify
        _verify = False
        if len(_correctness) != 4:
            raise RuntimeError(f"Expected four real Gate/Up inputs, verified {len(_correctness)}")
        return _correctness.copy()


class ProfileAudit(ProfilingMixin, Audit):
    pass
