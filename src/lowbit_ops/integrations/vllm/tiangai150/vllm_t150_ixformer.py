"""Connect the CoreX 4.5 ixFormer INT8 operations to vLLM 0.24 on BI-V150."""

from functools import cache


_prefill_verification_enabled = False
_projection_samples = {}


def enable_prefill_verification():
    global _prefill_verification_enabled
    _prefill_verification_enabled = True


def verify_projection():
    if set(_projection_samples) != {"prefill", "decode"}:
        raise RuntimeError(f"missing shared GEMM samples: {_projection_samples.keys()}")
    results = {}
    for phase, (m, inputs, weight, row_scale, weight_scale, output) in _projection_samples.items():
        reference = inputs.cpu().int() @ weight.cpu().int().T
        reference = reference.float() * row_scale.cpu().float().reshape(-1, 1)
        reference = (reference * weight_scale.cpu().float().reshape(1, -1)).to(output.dtype).float()
        difference = (output.cpu().float() - reference).norm()
        error = (difference / reference.norm().clamp_min(1e-12)).item()
        if not error < 0.01:
            raise RuntimeError(f"shared GEMM {phase} relative L2 is {error:.7g}")
        results[phase] = {"m": m, "n": weight.size(0), "k": weight.size(1), "relative_l2": error}
    return results


@cache
def install_float_moe():
    import torch
    from ixformer.inference import functions as ixf
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import UnquantizedFusedMoEMethod
    from vllm.platforms import current_platform

    if current_platform.vendor_name != "iluvatar":
        raise RuntimeError("the floating-point ixFormer binding requires the Iluvatar platform")
    reported = set()

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
        if (layer.expert_map is not None or shared_experts is not None or shared_experts_input is not None
                or layer.apply_router_weight_on_input or layer.activation.value != "silu"):
            raise ValueError("this binding supports Qwen3 MoE with tensor parallelism and SwiGLU")
        ids = topk_ids.to(torch.int32).contiguous()
        src_dst, dst_src, sizes, _ = ixf.moe_compute_token_index(ids, layer.global_num_experts)
        expanded = ixf.moe_expand_input(x, dst_src, ids.numel(), ids.size(1), src_dst)
        decode = x.size(0) == 1
        product = ixf.moe_w16a16_group_gemv if decode else ixf.moe_w16a16_group_gemm
        sizes = sizes if decode else sizes.cpu()
        intermediate = product(expanded, layer.w13_weight, x.dtype, sizes, format="TN")
        activated = ixf.silu_and_mul(intermediate)
        experts = product(activated, layer.w2_weight, x.dtype, sizes, dst_to_src=dst_src, format="TN")
        if decode not in reported:
            reported.add(decode)
            print(f"FLAGOS_T150_FLOAT_MOE {'decode' if decode else 'prefill'} ixFormer {x.dtype}", flush=True)
        return ixf.moe_output_reduce_sum(
            input=experts.view(x.size(0), ids.size(1), -1), topk_weight=topk_weights, scaling_factor=1.0,
        )

    UnquantizedFusedMoEMethod.apply = apply


@cache
def install(shared_gemm=False, verify_shared_gemm=False, portable=False):
    import torch
    from compressed_tensors.quantization import QuantizationStrategy
    from ixformer.inference import functions as ixf
    from vllm.model_executor.kernels.linear import _POSSIBLE_INT8_KERNELS
    from vllm.model_executor.kernels.linear.scaled_mm.triton import TritonInt8ScaledMMLinearKernel
    from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        CompressedTensorsMoEMethod,
        compressed_tensors_moe_w8a8_int8 as moe_scheme,
    )
    from vllm.platforms import PlatformEnum, current_platform

    if current_platform.vendor_name != "iluvatar":
        raise RuntimeError("the ixFormer binding requires the Iluvatar platform")
    if verify_shared_gemm and not shared_gemm:
        raise ValueError("GEMM verification requires the shared GEMM to be enabled")
    if shared_gemm:
        from lowbit_ops.ops.gemm.kernels import scaled_int8_gemm
    if portable:
        from lowbit_ops.integrations.vllm.tiangai150.vllm_t150_portable import dense, moe
    reported_dispatches = set()

    class IxFormerLinear(TritonInt8ScaledMMLinearKernel):
        @classmethod
        def is_supported(cls, compute_capability=None):
            return True, None

        @classmethod
        def can_implement(cls, config):
            supported = config.is_channelwise and not config.is_static_input_scheme and config.input_symmetric
            return supported, None if supported else "requires channelwise weights and dynamic symmetric activations"

        def apply_weights(self, layer, x, bias=None):
            weight_kn, weight_scale, *_ = self._get_layer_params(layer)
            if portable:
                return dense(layer, x, weight_kn.T, weight_scale, bias, ixf.dynamic_scaled_int8_quant)
            value = x.reshape(-1, x.shape[-1]).contiguous()
            quantized = torch.empty_like(value, dtype=torch.int8)
            row_scale = torch.empty((value.size(0), 1), device=value.device, dtype=torch.float32)
            ixf.dynamic_scaled_int8_quant(quantized, value, row_scale)
            weight = weight_kn.T
            if shared_gemm and layer.prefix.endswith("layers.0.self_attn.o_proj"):
                if bias is not None:
                    raise ValueError("the selected Qwen3 output projection must have no bias")
                output = scaled_int8_gemm(quantized, weight, row_scale, weight_scale, output_dtype=x.dtype)
                m = value.size(0)
                if m == 1 and torch.cuda.is_current_stream_capturing():
                    phase = "decode"
                elif m > 1 and (not verify_shared_gemm or _prefill_verification_enabled):
                    phase = "prefill"
                else:
                    phase = None
                if phase and phase not in reported_dispatches:
                    reported_dispatches.add(phase)
                    print(f"FLAGOS_T150_SHARED_GEMM {phase} {layer.prefix} M={m}", flush=True)
                    if verify_shared_gemm:
                        rows = min(m, 8)
                        _projection_samples[phase] = (
                            m, quantized[:rows].clone(), weight, row_scale[:rows].clone(),
                            weight_scale, output[:rows].clone(),
                        )
            else:
                output = ixf.w8a8(quantized, weight, row_scale, weight_scale, bias=bias, out_dtype=x.dtype, format="TN")
            return output.view(*x.shape[:-1], weight_kn.size(1))

    class IxFormerLinearScheme(compressed_tensors.CompressedTensorsW8A8Int8):
        @classmethod
        def get_min_capability(cls):
            return 71

    class IxFormerMoEScheme(moe_scheme.CompressedTensorsW8A8Int8MoEMethod):
        def __init__(self, weight_quant, input_quant, moe, layer_name=None):
            CompressedTensorsMoEMethod.__init__(self, moe)
            if (weight_quant.strategy != QuantizationStrategy.CHANNEL
                    or input_quant.strategy != QuantizationStrategy.TOKEN
                    or not input_quant.dynamic or not input_quant.symmetric or not weight_quant.symmetric):
                raise ValueError("ixFormer W8A8 MoE requires symmetric INT8 scales per channel and per token")
            self.weight_quant = weight_quant
            self.input_quant = input_quant
            self.static_input_scales = False

        def process_weights_after_loading(self, layer):
            if portable:
                # The Triton expert tiles load the reduction dimension contiguously.
                return
            for name in ("w13_weight", "w2_weight"):
                weight = getattr(layer, name)
                weight_kn = weight.transpose(-1, -2).contiguous()
                setattr(layer, name, torch.nn.Parameter(weight_kn, requires_grad=False))

        def maybe_make_prepare_finalize(self, routing_tables=None):
            return None

        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            if (layer.expert_map is not None or shared_experts is not None or shared_experts_input is not None
                    or layer.apply_router_weight_on_input or layer.activation.value != "silu"):
                raise ValueError("this binding supports Qwen3 MoE with tensor parallelism and SwiGLU")
            if portable:
                return moe(layer, x, topk_weights, topk_ids, ixf)
            ids = topk_ids.to(torch.int32).contiguous()
            src_dst, dst_src, sizes, _ = ixf.moe_compute_token_index(ids, layer.global_num_experts)
            codes, scales = ixf.moe_expand_input_dynamic_scaled_int8(
                hidden_states=x, dst_to_src=dst_src, dst_tokens=ids.numel(), topk=ids.size(1),
                src_to_dst=src_dst, topk_ids=None, smooth_scales=None,
            )
            decode = x.size(0) == 1
            product = ixf.moe_w8a8_group_gemv if decode else ixf.moe_w8a8_group_gemm
            sizes = sizes if decode else sizes.cpu()
            layout = 0 if decode else "NN"
            gates = product(
                input=codes, weight=layer.w13_weight, i_scales=scales, w_scales=layer.w13_weight_scale,
                output_dtype=x.dtype, tokens_per_experts=sizes, format=layout,
            )
            codes, scales = ixf.activation_dynamic_scaled_int8(
                input=gates, bias=None, smooth_scales=None, dst_to_src=dst_src, topk_ids=None, act_type="swiglu",
            )
            experts = product(
                input=codes, weight=layer.w2_weight, i_scales=scales, w_scales=layer.w2_weight_scale,
                output_dtype=x.dtype, tokens_per_experts=sizes, dst_to_src=dst_src, format=layout,
            )
            return ixf.moe_output_reduce_sum(
                input=experts.view(x.size(0), ids.size(1), -1), topk_weight=topk_weights, scaling_factor=1.0,
            )

    _POSSIBLE_INT8_KERNELS.setdefault(PlatformEnum.OOT, []).insert(0, IxFormerLinear)
    compressed_tensors.CompressedTensorsW8A8Int8 = IxFormerLinearScheme
    moe_scheme.CompressedTensorsW8A8Int8MoEMethod = IxFormerMoEScheme
    print("FLAGOS_T150_IXFORMER W8A8 dense, grouped GEMM prefill, grouped GEMV decode", flush=True)
