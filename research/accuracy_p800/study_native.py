"""Factor the vendor checkpoint into attention projections and routed experts.

X uses BF16 experts and W8A8 attention projections. Y uses W8A8 experts and
BF16 projections. Switch the input RMS weight with QKV. No custom operators.
"""
from contextlib import ExitStack
import json
from pathlib import Path

from vllm_xpu.v1.worker.xpu_worker import XPUWorker


class CompositionWorker(XPUWorker):
    def load_model(self, *args, **kwargs):
        from safetensors import safe_open
        from vllm.model_executor.layers.fused_moe import FusedMoE
        from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
        from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
        from vllm_xpu.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
            KunlunCompressedTensorsConfig,
        )
        from vllm_xpu.model_executor.layers.quantization.compressed_tensors_moe import (
            KunlunUnquantizedFusedMoEMethod,
        )
        root = Path("/models/Qwen3-30B-A3B-Instruct-2507")
        weights = json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
        arm = json.loads(Path("/probe/study.json").read_bytes())["arms"]
        assert arm in ("X", "Y")
        orig_method = KunlunCompressedTensorsConfig.get_quant_method
        orig_iterator = DefaultModelLoader.get_all_weights
        selected, loaded, ignored = set(), set(), set()

        def method(cfg, layer, prefix):
            if arm == "X" and isinstance(layer, FusedMoE):
                selected.add(prefix)
                return KunlunUnquantizedFusedMoEMethod(layer.moe_config)
            if arm == "Y" and isinstance(layer, LinearBase) and prefix.endswith((".self_attn.qkv_proj", ".self_attn.o_proj")):
                selected.add(prefix)
                return UnquantizedLinearMethod()
            return orig_method(cfg, layer, prefix)

        def restore(key):
            if arm == "X":
                return ".mlp.experts." in key
            return ".self_attn." in key and "_proj." in key or key.endswith(".input_layernorm.weight")

        def replaced(loader, *a, **kw):
            with ExitStack() as stack:
                files = {}
                for key, value in orig_iterator(loader, *a, **kw):
                    if not restore(key):
                        yield key, value
                    elif key.endswith(".weight_scale"):
                        ignored.add(key)
                    else:
                        file = weights[key]
                        if file not in files:
                            files[file] = stack.enter_context(safe_open(
                                root / file, framework="pt", device="cpu"))
                        raw = files[file].get_tensor(key)
                        assert value.shape == raw.shape and key not in loaded
                        loaded.add(key)
                        yield key, raw

        KunlunCompressedTensorsConfig.get_quant_method = method
        DefaultModelLoader.get_all_weights = replaced
        try:
            result = super().load_model(*args, **kwargs)
        finally:
            KunlunCompressedTensorsConfig.get_quant_method = orig_method
            DefaultModelLoader.get_all_weights = orig_iterator
        assert loaded == {key for key in weights if restore(key)}
        assert ignored == {key + "_scale" for key in loaded if ".input_layernorm." not in key}
        assert len(selected) == {"X": 48, "Y": 96}[arm], (arm, len(selected))
        evidence = dict(methods=len(selected), replacements=len(loaded), skipped_scales=len(ignored))
        print("VENDOR_FACTOR", arm, evidence, flush=True)
        Path("/probe/results/vendor_factor.json").write_text(json.dumps(evidence) + "\n")
        return result
