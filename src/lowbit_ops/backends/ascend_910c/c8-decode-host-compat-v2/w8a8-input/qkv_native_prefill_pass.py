"""Replace the 32K QKV normalization/quantization boundary before AOT lowering."""

import operator
import os
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import torch
from torch.fx import Node

from qkv_native_vector_runtime import prepare


ROWS, HIDDEN, OUTPUTS, EPSILON = 32768, 2048, 2560, 1e-6
MODE = "control"
CALLS = 0
NATIVE_CALLS = 0
CHECKS = {}


def pin():
    return os.environ["FLAGOS_QKV_SHA256"]


def select(mode):
    global MODE, CALLS, NATIVE_CALLS
    assert mode in ("control", "native", "verify")
    MODE, CALLS, NATIVE_CALLS = mode, 0, 0
    CHECKS.clear()


def take_status(rank):
    status = dict(rank=rank, mode=MODE, calls=NATIVE_CALLS, graph_calls=CALLS,
                  checks=dict(CHECKS), binary_sha256=pin())
    select(MODE)
    return status


def relative_l2(actual, expected):
    difference = actual.float() - expected.float()
    return float(difference.norm() / expected.float().norm().clamp_min(1e-20))


def verify(x, residual, gamma, codes, scales, next_residual, eps):
    rows = torch.tensor([0, 1, ROWS // 3, ROWS * 2 // 3, ROWS - 2, ROWS - 1], device=x.device)

    def sampled(tensor):
        return tensor.index_select(0, rows).cpu()

    total = sampled(x).float() + sampled(residual).float()
    unit = (total * torch.rsqrt(total.square().mean(-1, keepdim=True) + eps)).bfloat16()
    normal = (unit.float() * gamma.cpu().float()).bfloat16().float()
    expected_scales = normal.abs().amax(-1) / 127
    divisor = torch.where(expected_scales > 0, expected_scales, 1.0)
    expected_codes = (normal / divisor[:, None]).round().clamp(-127, 127).to(torch.int8)
    got_codes, got_scales = sampled(codes), sampled(scales)
    reconstructed = got_codes.float() * got_scales[:, None]
    expected = expected_codes.float() * expected_scales[:, None]
    result = dict(rows=rows.numel(), quant_l2=relative_l2(reconstructed, expected),
                  scale_l2=relative_l2(got_scales, expected_scales),
                  codes_differ=int(got_codes.ne(expected_codes).sum()),
                  residual_exact=sampled(next_residual).equal(total.bfloat16()))
    assert result["residual_exact"] and result["quant_l2"] < .01, result
    return result


@torch.library.custom_op("flagos::qkv_norm_quant", mutates_args=())
def qkv_norm_quant(x: torch.Tensor, residual: torch.Tensor, gamma: torch.Tensor,
                   eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    global CALLS, NATIVE_CALLS
    if x.shape == (ROWS, HIDDEN):
        CALLS += 1
        if MODE != "control":
            assert eps == EPSILON and x.is_contiguous() and residual.is_contiguous()
            codes, scales, next_residual = prepare(x, residual, gamma)
            NATIVE_CALLS += 1
            if MODE == "verify" and NATIVE_CALLS in (1, 47):
                CHECKS[str(NATIVE_CALLS)] = verify(x, residual, gamma, codes, scales, next_residual, eps)
            return codes, scales, next_residual
    normalized, _, next_residual = torch.ops._C_ascend.npu_add_rms_norm_bias(x, residual, gamma, None, eps)
    codes, scales = torch.ops.npu.npu_dynamic_quant(normalized)
    return codes, scales, next_residual


@qkv_norm_quant.register_fake
def _(x, residual, gamma, eps):
    return x.new_empty(x.shape, dtype=torch.int8), x.new_empty(x.shape[:-1], dtype=torch.float32), x.new_empty(x.shape)


def get_outputs(node):
    result = {}
    for user in node.users:
        if user.op != "call_function" or user.target is not operator.getitem or len(user.args) != 2:
            return {}
        index = user.args[1]
        if not isinstance(index, int) or index in result:
            return {}
        result[index] = user
    return result


def is_qkv_projection(node, codes, scales, quant_matmul):
    if node.op != "call_function" or node.target not in quant_matmul or len(node.args) < 3:
        return False
    if node.args[0] is not codes or node.kwargs.get("pertoken_scale") is not scales:
        return False
    weight = node.args[1]
    if not isinstance(weight, Node):
        return False
    tensor = weight.meta.get("val", weight.meta.get("example_value"))
    if tensor is None:
        return "qkv_proj" in weight.name
    return tensor.dtype == torch.int8 and tuple(tensor.shape) == (HIDDEN, OUTPUTS)


def overloads(packet):
    return packet, packet.default


def fuse(graph):
    dynamic = overloads(torch.ops.npu.npu_dynamic_quant)
    add_rms = overloads(torch.ops._C_ascend.npu_add_rms_norm_bias)
    quant_matmul = overloads(torch.ops.npu.npu_quant_matmul)
    fused = torch.ops.flagos.qkv_norm_quant.default
    matches = 0
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in dynamic or len(node.args) != 1 or node.kwargs:
            continue
        norm_out = node.args[0]
        if not isinstance(norm_out, Node) or norm_out.target is not operator.getitem:
            continue
        norm, index = norm_out.args
        if not isinstance(norm, Node) or index != 0 or norm.target not in add_rms:
            continue
        if len(norm.args) != 5 or norm.kwargs:
            continue
        x, residual, gamma, bias, eps = norm.args
        if bias is not None or eps != EPSILON or len(norm_out.users) != 1:
            continue
        normalized = get_outputs(norm)
        quantized = get_outputs(node)
        if set(normalized) != {0, 2} or set(quantized) != {0, 1}:
            continue
        codes, scales = quantized[0], quantized[1]
        if len(codes.users) != 1 or len(scales.users) != 1:
            continue
        matmul, = codes.users
        if not is_qkv_projection(matmul, codes, scales, quant_matmul):
            continue
        previous = (codes, scales, normalized[2])
        with graph.inserting_before(norm):
            replacement = graph.call_function(fused, args=(x, residual, gamma, eps))
            for field in ("val", "example_value"):
                if all(field in old.meta for old in previous):
                    replacement.meta[field] = tuple(old.meta[field] for old in previous)
            for result_index, old in enumerate(previous):
                output = graph.call_function(operator.getitem, args=(replacement, result_index))
                output.meta.update(old.meta)
                old.replace_all_uses_with(output)
        for dead in (*previous, node, norm_out, norm):
            graph.erase_node(dead)
        matches += 1
    if matches:
        graph.lint()
        print("FLAGOS_QKV_GRAPH_MATCHES", matches, flush=True)
    return matches


def install():
    from vllm_ascend.compilation.compiler_interface import AscendCompiler

    image = Path("/qkv-native/qkv-native.o")
    assert sha256(image.read_bytes()).hexdigest() == pin()
    original = AscendCompiler.compile
    if getattr(original, "_flagos_native_qkv", False):
        return

    def compile_with_qkv(compiler, graph, example_inputs, compiler_config, compile_range, key=None):
        edited = deepcopy(graph)
        if fuse(edited.graph):
            edited.recompile()
            graph = edited
        return original(compiler, graph, example_inputs, compiler_config, compile_range, key)

    compile_with_qkv._flagos_native_qkv = True
    AscendCompiler.compile = compile_with_qkv
