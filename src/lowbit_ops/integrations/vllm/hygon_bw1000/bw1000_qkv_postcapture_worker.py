"""Prepare the QKV weight tiles after the frozen Decode graph is captured."""

import torch

from lowbit_ops.backends.hygon_bw1000.gemm import scaled_projection as row_major_projection
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_paired_gate_worker import Audit as BaseAudit, Worker as BaseWorker, pipeline, shared
from lowbit_ops.integrations.vllm.hygon_bw1000.bw1000_profile_worker import ProfilingMixin
from lowbit_ops.ops.rmsnorm.kernels import _rmsnorm
from lowbit_ops.backends.hygon_bw1000.production.qkv_block_pointer_panels_probe import panel
from lowbit_ops.backends.hygon_bw1000.production.qkv_norm_tile_panels_probe import _rmsnorm_tile_panel, _tile_panel_gemm
from lowbit_ops.backends.hygon_bw1000.production.residual_norm_layout_probe import reference
from lowbit_ops.validation.reference import relative_l2


M, N, K, PANEL, TILE = 8192, 5120, 2048, 64, 256
FEATURES = ("qkv_norm_tile_write", "qkv_tile_projection")
VALIDATING = False
CHECKS = []


def _logical_activations(codes):
    return codes.view(M // TILE, K // PANEL, TILE, PANEL).transpose(1, 2).contiguous().view(M, K)


def _verify_norm(value, residual, gamma, epsilon, codes, scale, next_residual, output):
    expected_out, expected_residual, expected_codes, expected_scale = reference(value, residual, gamma, epsilon)
    logical = _logical_activations(codes)
    oracle = {
        "normalized_l2": relative_l2(output.float().cpu(), expected_out.float().cpu()),
        "residual_l2": relative_l2(next_residual.cpu(), expected_residual.cpu()),
        "restored_l2": relative_l2((logical.float() * scale[:, None]).cpu(),
                                  (expected_codes.float() * expected_scale[:, None]).cpu()),
    }
    if not all(0 <= v < .01 for v in oracle.values()):
        raise RuntimeError(f"QKV tile RMSNorm changed its PyTorch contract {oracle}")
    row_codes = torch.empty_like(codes)
    row_scale, row_residual, row_output = torch.empty_like(scale), torch.empty_like(next_residual), torch.empty_like(output)
    _rmsnorm[(M,)](value, residual, gamma, row_codes, row_scale, row_residual, row_output,
                   K, epsilon, True, True, True, num_warps=4, enable_fp_fusion=False)
    if not all(torch.equal(a, b) for a, b in zip(
        (logical, scale, next_residual, output), (row_codes, row_scale, row_residual, row_output), strict=True
    )):
        raise RuntimeError("Tile write changed existing Qwen3 RMSNorm codes, scales or BF16 output")
    codes._bw1000_qkv_norm_check = dict(
        all_values_match_current=True, compared_codes=logical.numel(), **oracle,
    )


def _verify_qkv(codes, weight, xs, ws, y):
    logical = _logical_activations(codes)
    old = row_major_projection(logical, weight, xs, ws, output_dtype=y.dtype)
    if not torch.equal(old, y):
        raise RuntimeError("Fused runtime QKV panel changed the existing projection output")
    a, b = logical.split(1024, dim=1)
    left, right = weight.split(1024, dim=1)
    exact = torch.mm(a.float(), left.float().T).int()
    exact.add_(torch.mm(b.float(), right.float().T).int())
    expected = (exact.float() * xs[:, None] * ws).to(y.dtype)
    err = relative_l2(y.cpu(), expected.cpu())
    if not 0 <= err < .01:
        raise RuntimeError(f"QKV panel PyTorch L2 {err}")
    CHECKS.append(dict(norm=codes._bw1000_qkv_norm_check, qkv_bitwise=True,
                       qkv_relative_l2=err, qkv_elements=y.numel()))


class Worker(BaseWorker):
    def load_model(self, *args, **kwargs):
        from vllm.model_executor.layers.layernorm import RMSNorm
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer

        result = super().load_model(*args, **kwargs)
        layers = [(name, layer) for name, layer in self.model_runner.model.named_modules()
                  if isinstance(layer, Qwen3MoeDecoderLayer)]
        by_index = {int(name.split(".")[-1]): layer for name, layer in layers}
        if len(layers) != 48 or set(by_index) != set(range(48)):
            raise RuntimeError("QKV tile path expects the frozen 48-layer Qwen3 checkpoint")

        original_norm = RMSNorm.forward
        original_project = pipeline.scaled_projection
        self._bw1000_qkv_weight_refs = []
        with torch.no_grad():
            for index, layer in sorted(by_index.items()):
                if index == 0:
                    continue
                weight = layer.self_attn.qkv_proj.weight
                if weight.shape != (N, K) or weight.dtype != torch.int8 or not weight.is_contiguous():
                    raise RuntimeError(f"QKV layer {index} no longer uses the expected static INT8 weights")
                self._bw1000_qkv_weight_refs.append(weight)
                layer.input_layernorm._bw1000_qkv_weight_ptr = weight.data_ptr()
                layer.input_layernorm._bw1000_qkv_check_this = index == 47
        for feature in FEATURES:
            pipeline._FEATURE_COUNTS[feature] = 47 * 4

        def norm(self, value, residual=None):
            pointer = getattr(self, "_bw1000_qkv_weight_ptr", None)
            if (pointer is None or not pipeline._prefill_feature(FEATURES[0]) or value.shape != (M, K)
                    or value.dtype != torch.bfloat16 or residual is None or not value.is_contiguous()
                    or not residual.is_contiguous() or residual.dtype != torch.bfloat16 or residual.shape != value.shape
                    or self.variance_epsilon != 1.0e-6 or not self.weight.is_contiguous()):
                return original_norm(self, value, residual)
            output, next_residual = torch.empty_like(value), torch.empty_like(value)
            codes = torch.empty(value.shape, dtype=torch.int8, device=value.device)
            scale = torch.empty(M, dtype=torch.float32, device=value.device)
            _rmsnorm_tile_panel[(M,)](
                value, residual, self.weight, codes, scale, next_residual, output, M, K, PANEL, 1.0e-6,
                True, ".cs", 0, TILE, num_warps=4, enable_fp_fusion=False,
            )
            codes._bw1000_qkv_tile_weight_ptr = pointer
            if VALIDATING and self._bw1000_qkv_check_this:
                _verify_norm(value, residual, self.weight, self.variance_epsilon, codes, scale, next_residual, output)
            shared._NORM_CODES[output.data_ptr()] = (codes, scale)
            shared._count("rmsnorm_int8", M)
            pipeline._record_feature(FEATURES[0])
            return output, next_residual

        def project(codes, weight, xs, ws, *, output_dtype, out=None):
            owner = getattr(codes, "_bw1000_qkv_tile_weight_ptr", None)
            if owner is None:
                return original_project(codes, weight, xs, ws, output_dtype=output_dtype, out=out)
            packed = getattr(weight, "_bw1000_qkv_packed_weight", None)
            if (owner != weight.data_ptr() or packed is None or not pipeline._prefill_feature(FEATURES[1])
                    or (codes.shape, weight.shape) != ((M, K), (N, K)) or output_dtype != torch.bfloat16
                    or xs.shape not in ((M,), (M, 1)) or ws.shape not in ((N,), (N, 1))):
                raise RuntimeError("QKV tile activations reached an incompatible consumer")
            if out is None:
                out = torch.empty((M, N), dtype=output_dtype, device=codes.device)
            elif out.shape != (M, N) or out.dtype != output_dtype or out.device != codes.device or not out.is_contiguous():
                raise ValueError("QKV tile projection requires a contiguous BF16 destination")
            _tile_panel_gemm[(M // TILE * (N // 256),)](
                codes, packed, xs, ws, out, M, N, K, TILE, 256, PANEL, 4, 5, True, True,
                num_warps=8, num_stages=2, kpack=2, enable_fp_fusion=False,
            )
            pipeline._record_feature(FEATURES[1])
            if VALIDATING and hasattr(codes, "_bw1000_qkv_norm_check"):
                _verify_qkv(codes, weight, xs.reshape(-1), ws.reshape(-1), out)
            return out

        RMSNorm.forward = norm
        pipeline.scaled_projection = project
        return result


class Audit(BaseAudit):
    def portable_capture(self):
        evidence = super().portable_capture()
        if evidence["qkv"] != 48 or evidence["packed_gemv"]["qkv_gemv"] != 48:
            raise RuntimeError("QKV Decode capture must precede panel allocation")
        weights = self._bw1000_qkv_weight_refs
        if len(weights) != 47 or any(hasattr(w, "_bw1000_qkv_packed_weight") for w in weights):
            raise RuntimeError("Unexpected early QKV panel allocation")
        torch.cuda.synchronize()
        packed = torch.empty((len(weights), K // PANEL, N, PANEL), dtype=torch.int8,
                             device=weights[0].device)
        with torch.no_grad():
            for slot, weight in enumerate(weights):
                item = packed[slot]
                item.copy_(panel(weight, PANEL))
                weight._bw1000_qkv_packed_weight = item
        torch.cuda.synchronize()
        evidence["qkv_panel_preparation"] = dict(phase="after_decode_capture", weights=len(weights),
                                                  bytes=packed.numel() * packed.element_size())
        return evidence

    def begin_qkv_panel_validation(self):
        global VALIDATING
        CHECKS.clear()
        VALIDATING = True
        return True

    def finish_qkv_panel_validation(self):
        global VALIDATING
        VALIDATING = False
        if len(CHECKS) != 4:
            raise RuntimeError(f"QKV tile verification expected four real Prefill inputs, got {len(CHECKS)}")
        return CHECKS.copy()


class ProfileAudit(ProfilingMixin, Audit):
    pass
