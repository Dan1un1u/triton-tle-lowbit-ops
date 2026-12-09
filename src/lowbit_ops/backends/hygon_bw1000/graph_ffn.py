"""Specialize the batch-one Down GEMV and weighted reduction in the Decode graph."""

import torch

from lowbit_ops.backends.hygon_bw1000 import graph_gemv as graph_gemv
from lowbit_ops.backends.hygon_bw1000.decode_epilogue import down_and_combine


routing = graph_gemv.graph_routing
shared = graph_gemv.shared
_original = routing._original_moe
_combines = 0


def _decode_moe(self, layer, x, topk_weights, topk_ids, shared_experts_input=None, use_nn_moe=False,
                i_q=None, i_s=None, shared_output=None, routed_scaling_factor=None):
    global _combines
    if (x.shape != (1,2048) or x.dtype != torch.bfloat16 or topk_ids.shape != (1,8)
            or topk_weights.shape != (1,8) or not topk_weights.is_contiguous()
            or (routed_scaling_factor is not None and not isinstance(routed_scaling_factor,(float,int)))):
        return _original(self,layer,x,topk_weights,topk_ids,shared_experts_input,use_nn_moe,
                         i_q,i_s,shared_output,routed_scaling_factor)
    if layer.expert_map is not None or layer.apply_router_weight_on_input or shared_output is not None:
        raise RuntimeError("Decode fusion requires local experts and post-Down router scores")
    code,scale=shared._take_codes(x)
    ids=topk_ids.reshape(-1).to(torch.int32).contiguous()
    gates=shared.indexed_expert_int8_gemm(code,layer.w13_weight,scale,layer.w13_weight_scale,
                                        ids,output_dtype=x.dtype)
    hidden,hidden_scale=shared.swiglu_int8(gates)
    factor=1.0 if routed_scaling_factor is None else routed_scaling_factor
    out=down_and_combine(hidden,layer.w2_weight,hidden_scale,layer.w2_weight_scale,ids,topk_weights,
                         factor=factor,tile_n=4,tile_k=64,warps=4)
    for name in ("gate_up","swiglu","down"):
        shared._count(name,1)
    graph_gemv._count("down_gemv")
    if shared._COUNT_CAPTURE and torch.cuda.is_current_stream_capturing():
        _combines+=1
    return out


class Worker(graph_gemv.Worker):
    def load_model(self, *args, **kwargs):
        routing._original_moe = _decode_moe
        return super().load_model(*args, **kwargs)


class Audit(graph_gemv.Audit):
    def portable_capture(self):
        report=super().portable_capture()
        if _combines != report["down"]:
            raise RuntimeError(f"Captured {_combines} fused Decode Down reductions")
        return dict(report, fused_down_combine=_combines)
