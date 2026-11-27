"""An out-of-tree vLLM quantization method for Llama layer 0 Down."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

from w4a8.reference import pack_weight_codes, relative_l2, torch_w4a8_reference


METHOD = "htp_w4a8_down"
LAYER = "model.layers.0.mlp.down_proj"


class DownMethod(UnquantizedLinearMethod):
    def __init__(self, fixture, trace):
        self.fixture = fixture
        self.trace = trace

    def process_weights_after_loading(self, layer):
        device = layer.weight.device
        with np.load(self.fixture, allow_pickle=False) as data:
            weights = torch.from_numpy(data["weight_i4_codes"])
            scales = torch.from_numpy(data["weight_scales"])
            self.activation_scale = float(data["activation_scale"].item())
            self.zero_point = int(data["activation_zero_point"].item())
        if weights.shape != layer.weight.shape:
            raise ValueError(f"HTP Down weights {weights.shape} != model layer {layer.weight.shape}")
        packed, sums = pack_weight_codes(weights)
        layer.weight = torch.nn.Parameter(packed.to(device), requires_grad=False)
        layer.register_buffer("w4_scales", scales.to(device))
        layer.register_buffer("w4_sums", sums.to(device))
        if self.trace is not None:
            self.reference_weights = weights
            self.reference_scales = scales

    def apply(self, layer, x, bias=None):
        from w4a8.linear import w4a8_linear

        flat = x.reshape(-1, x.shape[-1])
        a = (flat.float() / self.activation_scale + self.zero_point + 0.5)
        a = a.floor_().clamp_(0, 255).to(torch.uint8)
        output = w4a8_linear(
            a, layer.weight, layer.w4_scales, layer.w4_sums,
            self.activation_scale, self.zero_point, output_dtype=x.dtype,
        ).view(*x.shape[:-1], layer.w4_scales.numel())
        if bias is not None:
            output = output + bias
        if self.trace is not None:
            reference = torch_w4a8_reference(
                a.cpu(), self.reference_weights, self.reference_scales,
                self.activation_scale, self.zero_point,
            ).to(x.dtype).view_as(output)
            if bias is not None:
                reference = reference + bias.cpu()
            error = relative_l2(output.cpu(), reference)
            if not error < 0.01:
                raise RuntimeError(f"{LAYER} W4A8 relative L2 exceeds the limit: {error:.8g}")
            with self.trace.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "layer": LAYER, "kernel": "_w4a8_linear",
                    "rows": flat.shape[0], "dtype": str(x.dtype), "device": x.device.type,
                    "relative_l2": error,
                }) + "\n")
        return output


class DownConfig(QuantizationConfig):
    def __init__(self):
        super().__init__()
        self.fixture = Path(os.environ["HTP_W4A8_DOWN_FIXTURE"])
        trace_path = os.environ.get("HTP_W4A8_DOWN_TRACE")
        self.trace = Path(trace_path) if trace_path else None

    def get_name(self):
        return METHOD

    def get_supported_act_dtypes(self):
        return [torch.float16, torch.bfloat16]

    @classmethod
    def get_min_capability(cls):
        return 0

    @classmethod
    def get_config_filenames(cls):
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            if prefix == LAYER:
                return DownMethod(self.fixture, self.trace)
            return UnquantizedLinearMethod()
        return None


def register():
    register_quantization_config(METHOD)(DownConfig)
