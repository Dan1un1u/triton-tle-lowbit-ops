"""Diagnostic registration only, vLLM-MUSA 0.28 on S5000. Never a native result.

Mounted over the earlier vLLM 0.11 adapter ONLY for the compat-int8 arm.
Keep device reporting, arithmetic, all vLLM model classes and checkpoints intact.
"""
from functools import cache
from pathlib import Path
import json
import os


REGISTRATION = "s5000-int8-diag-v1"


@cache
def install():
    import vllm
    from vllm.platforms import current_platform, PlatformEnum
    from vllm.model_executor.kernels import linear
    from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors as ct
    from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kInt8StaticChannelSym, kInt8DynamicTokenSym,
    )
    if (not __debug__ or os.getenv("FLAGOS_S5000_VENDOR_INT8") != "1"
            or os.getenv("FLAGOS_S5000_SHARED") != "0"
            or os.getenv("FLAGOS_S5000_OFFICIAL_IMAGE") != "1"
            or not vllm.__version__.startswith("0.28.")
            or current_platform.device_type != "musa" or current_platform._enum != PlatformEnum.OOT):
        raise RuntimeError("Only for an isolated, non-native S5000 diagnostic")
    import triton
    assert triton.__version__.startswith("3.6.") and Path(triton.__file__).is_relative_to("/flagtree")
    config = json.loads(Path("/models/int8/config.json").read_bytes())
    assert config["model_type"] == "qwen3_moe"
    q = config["quantization_config"]
    assert q["quant_method"] == "compressed-tensors"
    for item in q["config_groups"].values():
        for key, strategy, dynamic in (("weights","channel",False),("input_activations","token",True)):
            entry = item[key]
            assert entry["type"]=="int" and entry["num_bits"]==8 and entry["symmetric"]
            assert entry["strategy"]==strategy and entry["dynamic"] is dynamic
    assert ct.CompressedTensorsConfig.get_min_capability()==70
    assert ct.CompressedTensorsW8A8Int8.get_min_capability()==75
    # MUSA 3.1 and SM 7.x are different architectures. Restrict these changes
    # to this registration in the diagnostic subprocess. Never fake device properties.
    ct.CompressedTensorsConfig.get_min_capability=classmethod(lambda cls:31)
    ct.CompressedTensorsW8A8Int8.get_min_capability=classmethod(lambda cls:31)
    assert PlatformEnum.OOT not in linear._POSSIBLE_INT8_KERNELS
    linear._POSSIBLE_INT8_KERNELS[PlatformEnum.OOT]=[linear.TritonInt8ScaledMMLinearKernel]
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (
        compressed_tensors_moe_w8a8_int8 as moe,
    )
    # vLLM-MUSA attaches its quantization list later, on platform startup.
    # Register only this method's two exact keys while querying the stock selector.
    select=moe.select_int8_moe_backend
    def choose(*, config, weight_key, activation_key):
        assert (weight_key,activation_key)==(kInt8StaticChannelSym,kInt8DynamicTokenSym)
        before=TritonExperts.__dict__["_supports_quant_scheme"]
        def supports(w, a):
            return (w,a)==(weight_key,activation_key)
        TritonExperts._supports_quant_scheme=staticmethod(supports)
        try:
            chosen=select(config=config,weight_key=weight_key,activation_key=activation_key)
            assert chosen[1] is TritonExperts
            return chosen
        finally:
            TritonExperts._supports_quant_scheme=before
    moe.select_int8_moe_backend=choose
    print("S5000_DIAGNOSTIC_ONLY registered compressed-tensors INT8 Triton for MUSA",flush=True)
