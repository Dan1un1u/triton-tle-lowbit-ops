"""Use the shared W8A8 GEMM in vLLM's dynamic INT8 dense projections."""

from functools import wraps

import torch

from lowbit_ops.ops.gemm.kernels import scaled_int8_gemm


_installed = False
_verified = set()


def _check_first_call(target, output, weight, reference):
    rows, cols = output.shape
    phase = "decode" if rows <= 8 else "prefill"
    key = (phase, output.device, cols, weight.size(1))
    if key in _verified:
        return
    sample_rows = min(8, rows)
    expected = reference(sample_rows).float()
    difference = output[:sample_rows].float() - expected
    relative_l2 = difference.norm().item() / max(expected.norm().item(), 1e-12)
    if not relative_l2 < 0.01:
        raise RuntimeError(f"TLE GEMM and {target} stock GEMM differ by relative L2 {relative_l2:.7g}")
    print(
        f"FLAGOS_INT8_GEMM_VERIFIED phase={phase} target={target} "
        f"device={output.device} m={rows} n={cols} k={weight.size(1)} relative_l2={relative_l2:.7g}",
        flush=True,
    )
    _verified.add(key)


def _install_cuda():
    from vllm import _custom_ops
    from vllm.model_executor.kernels.linear.scaled_mm.cutlass import CutlassInt8ScaledMMLinearKernel

    stock_apply = CutlassInt8ScaledMMLinearKernel.apply_weights

    @wraps(stock_apply)
    def apply(self, layer, x, bias=None):
        config = self.config
        if (
            bias is not None or x.ndim != 2 or x.size(0) == 0
            or config.is_static_input_scheme or not config.input_symmetric or not config.is_channelwise
        ):
            return stock_apply(self, layer, x, bias)
        weight_kn, weight_scale, _, _, _ = self._get_layer_params(layer)
        quant, scale, _ = _custom_ops.scaled_int8_quant(x.contiguous())
        weight = weight_kn.T
        output = scaled_int8_gemm(quant, weight, scale, weight_scale, output_dtype=x.dtype)
        _check_first_call("cuda", output, weight, lambda rows: stock_apply(self, layer, x[:rows], bias))
        return output

    CutlassInt8ScaledMMLinearKernel.apply_weights = apply


def _install_ascend():
    import torch_npu
    from vllm_ascend.quantization.methods.w8a8_dynamic import AscendW8A8DynamicLinearMethod

    stock_load = AscendW8A8DynamicLinearMethod.process_weights_after_loading
    stock_apply = AscendW8A8DynamicLinearMethod.apply

    @wraps(stock_load)
    def load(self, layer):
        weight = layer.weight.detach()
        stock_load(self, layer)
        if weight.dtype == torch.int8 and getattr(layer, "_chunk_size", 0) == 0:
            layer._flagos_tle_weight = weight

    @wraps(stock_apply)
    def apply(self, layer, x, bias=None, *args, **kwargs):
        weight = getattr(layer, "_flagos_tle_weight", None)
        if weight is None or bias is not None or x.ndim != 2 or x.size(0) == 0:
            return stock_apply(self, layer, x, bias, *args, **kwargs)
        quant, scale = torch_npu.npu_dynamic_quant(x.contiguous(), dst_type=torch.int8)
        output = scaled_int8_gemm(quant, weight, scale, layer.weight_scale, output_dtype=x.dtype)
        _check_first_call("npu", output, weight, lambda rows: stock_apply(self, layer, x[:rows], bias, *args, **kwargs))
        return output

    AscendW8A8DynamicLinearMethod.process_weights_after_loading = load
    AscendW8A8DynamicLinearMethod.apply = apply


def register():
    global _installed
    if _installed:
        return
    if torch.version.cuda is None:
        _install_ascend()
    else:
        _install_cuda()
    _installed = True
