"""Exercise the vLLM-Ascend dense GEMM dispatch used by the W8A8 plugin."""

from importlib.metadata import version
import sys

import torch
import torch_npu
import triton
from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.platforms import current_platform
from vllm_ascend.ascend_config import init_ascend_config
from vllm_ascend.quantization.methods.w8a8_dynamic import AscendW8A8DynamicLinearMethod

import vllm_int8_plugin


def main():
    assert current_platform.device_type == "npu"
    device = torch.device("npu", int(sys.argv[2]) if len(sys.argv) > 2 else 0)
    torch.npu.set_device(device)
    torch.manual_seed(20261127)
    target = triton.runtime.driver.active.get_current_target()
    assert target.backend == "npu"
    print(f"ASCEND_TLE_RUNTIME vllm={version('vllm')} flagtree={version('flagtree')} target={target}", flush=True)

    stock_apply = AscendW8A8DynamicLinearMethod.apply
    vllm_int8_plugin.register()
    # Qwen3 2507 fused QKV dimensions at tensor parallel size two.
    layer = torch.nn.Module()
    layer.prefix = "model.layers.0.self_attn.qkv_proj"
    weight = torch.randint(-127, 128, (2560, 2048), dtype=torch.int8).to(device)
    layer.weight = torch.nn.Parameter(weight, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(
        torch.full((2560, 1), 0.003, device=device, dtype=torch.bfloat16), requires_grad=False
    )
    layer.weight_offset = torch.nn.Parameter(torch.zeros_like(layer.weight_scale), requires_grad=False)
    scheme = AscendW8A8DynamicLinearMethod()
    model = ModelConfig(model=sys.argv[1], dtype="bfloat16", enforce_eager=True, skip_tokenizer_init=True)
    config = VllmConfig(model_config=model)
    with set_current_vllm_config(config):
        init_ascend_config(config)
        scheme.process_weights_after_loading(layer)
        for rows in (1, 7, 8, 31, 32, 33, 64, 128, 8192):
            worst_error = 0.0
            for _ in range(4):
                x = torch.randn((rows, 2048), dtype=torch.bfloat16).to(device)
                result = scheme.apply(layer, x)
                assert result.shape == (rows, 2560) and result.dtype == torch.bfloat16
                expected = stock_apply(scheme, layer, x).float()
                error = ((result.float() - expected).norm() / expected.norm()).item()
                assert error < 0.01, f"M={rows} relative L2 {error:.7g}"
                worst_error = max(worst_error, error)
            print(f"ASCEND_TLE_SHAPE_OK m={rows} max_relative_l2={worst_error:.7g}", flush=True)
    torch.npu.synchronize()
    assert len(vllm_int8_plugin._verified) == 2
    print("ASCEND_TLE_DISPATCH_OK", flush=True)


if __name__ == "__main__":
    main()
