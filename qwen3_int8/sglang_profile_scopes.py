"""Label Qwen3 MoE work in SGLang diagnostics on CoreX."""

from functools import wraps

from torch.profiler import record_function


SCOPE_PREFIX = "flagos/profile/"


def _mark(owner, method, label):
    original = getattr(owner, method)

    @wraps(original)
    def profiled(*args, **kwargs):
        with record_function(SCOPE_PREFIX + label):
            return original(*args, **kwargs)

    setattr(owner, method, profiled)


def _mark_children(owner, children):
    original = owner.__init__

    @wraps(original)
    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        for path, method, label in children:
            child = self
            for name in path.split("."):
                child = getattr(child, name)
            _mark(child, method, label)

    owner.__init__ = initialize


def install_model_scopes(namespace):
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w8a8_int8 as int8_scheme,
    )

    attention = namespace["Qwen3MoeAttention"]
    _mark(attention, "forward", "attention")
    _mark(attention, "apply_qk_norm_rope", "attention/qk_norm_rope")
    _mark_children(attention, (
        ("qkv_proj", "forward", "attention/qkv"),
        ("attn", "forward", "attention/core_kv"),
        ("o_proj", "forward", "attention/output_projection"),
    ))

    moe = namespace["Qwen3MoeSparseMoeBlock"]
    _mark(moe, "forward", "moe")
    _mark_children(moe, (
        ("gate", "forward", "moe/router"),
        ("topk", "forward", "moe/topk"),
        ("experts", "forward", "moe/experts"),
    ))

    layer = namespace["Qwen3MoeDecoderLayer"]
    _mark_children(layer, (
        ("layer_communicator", "prepare_attn_and_capture_last_layer_outputs", "residual_norm"),
        ("layer_communicator", "prepare_mlp", "residual_norm"),
        ("layer_communicator", "postprocess_layer", "residual_norm"),
    ))

    model = namespace["Qwen3MoeForCausalLM"]
    _mark(model, "forward", "model")
    for method in ("all_reduce", "all_gather", "all_gather_into_tensor", "reduce_scatter_tensor"):
        _mark(GroupCoordinator, method, "collective")
    _mark(int8_scheme, "per_token_quant_int8", "int8_dynamic_quant")


def install_scheduler_scopes(scheduler):
    for method in ("recv_requests", "process_input_requests", "get_next_batch_to_run", "process_batch_result"):
        _mark(scheduler, method, "scheduler")
