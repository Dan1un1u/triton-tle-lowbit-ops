"""Use the shared W8A8 GEMM for Qwen3's first attention output projection."""

from functools import wraps
from inspect import signature

from quant_attention.reference import relative_l2
from qwen3_int8.int8_gemm import scaled_int8_gemm


def _verify(output, codes, weight, row_scale, channel_scale):
    rows = min(8, output.size(0))
    accumulator = codes[:rows].cpu().int() @ weight.cpu().int().T
    expected = accumulator.float() * row_scale[:rows].cpu().float().reshape(-1, 1)
    expected = (expected * channel_scale.cpu().float().reshape(1, -1)).to(output.dtype)
    error = relative_l2(output[:rows].cpu(), expected)
    if not error < 0.01:
        raise RuntimeError(f"shared W8A8 GEMM relative L2 against PyTorch is {error:.7g}")
    return error


def install(namespace):
    """Install into a private CoreX SGLang process before it loads weights."""
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_w8a8_int8 as int8_scheme,
    )

    attention = namespace["Qwen3MoeAttention"]
    initialize = attention.__init__
    arguments = signature(initialize)
    scheme = int8_scheme.CompressedTensorsW8A8Int8
    stock_apply = scheme.apply_weights
    verified = set()

    @wraps(initialize)
    def init(self, *args, **kwargs):
        params = arguments.bind(self, *args, **kwargs)
        params.apply_defaults()
        initialize(self, *args, **kwargs)
        if params.arguments["layer_id"] != 0:
            return
        projection = self.o_proj
        projection._flagos_t150_use_tle = True
        run_core = self.forward_core

        @wraps(run_core)
        def core(state):
            phase = "decode" if state[1].forward_mode.is_decode() else "prefill"
            projection._flagos_t150_phase = phase
            return run_core(state)

        self.forward_core = core

    @wraps(stock_apply)
    def apply(self, layer, x, bias, format="TN"):
        if not getattr(layer, "_flagos_t150_use_tle", False):
            return stock_apply(self, layer, x, bias, format)
        if (format != "TN" or bias is not None or x.ndim != 2
                or self.is_static_input_scheme or not self.input_symmetric):
            raise ValueError("the selected output projection needs symmetric per-token INT8 and TN weights")
        codes, row_scale = int8_scheme.per_token_quant_int8(x)
        weight, channel_scale = layer.weight.T, layer.weight_scale
        output = scaled_int8_gemm(codes, weight, row_scale, channel_scale, output_dtype=x.dtype)
        phase = layer._flagos_t150_phase
        shape = (phase, *x.shape, weight.size(0))
        if x.numel() and shape not in verified:
            error = _verify(output, codes, weight, row_scale, channel_scale)
            print(f"T150_TLE_GEMM phase={phase} device={x.device} m={x.size(0)} "
                  f"n={weight.size(0)} k={weight.size(1)} relative_l2={error:.7g}", flush=True)
            verified.add(shape)
        return output

    attention.__init__ = init
    scheme.apply_weights = apply
