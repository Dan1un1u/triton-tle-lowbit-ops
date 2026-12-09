"""Route the installed fusion's one-token graph calls to the per-head kernel."""
import importlib
from os import environ

import torch

from decode_qk_rope_by_head_v3 import launch


DECODE_QK_HEADS = environ.get("FLAGOS_DECODE_QK_HEADS") == "1"
WIDTHS = (2048, 256, 256)
EPSILON = 1e-6
CAPTURE_SAMPLES = (1, 3, 48)


def reference(qkv, q_weight, k_weight, table, positions):
    q, k, v = qkv.split(WIDTHS, dim=-1)
    c, s = table.index_select(0, positions).chunk(2, dim=-1)
    c, s = c[:, None, :], s[:, None, :]

    def normalize(value, weight):
        raw = value.unflatten(-1, (-1, 128)).float()
        reciprocal = torch.rsqrt(raw.square().mean(-1, keepdim=True) + EPSILON)
        a, b = (raw * reciprocal * weight.float()).bfloat16().chunk(2, dim=-1)
        return torch.cat((a * c - b * s, b * c + a * s), dim=-1).flatten(1)

    return normalize(q, q_weight), normalize(k, k_weight), v


class DecodeQkHeads:
    def __init__(self, rank):
        from vllm_ascend.ascend_forward_context import _EXTRA_CTX

        self.rank = rank
        self.context = _EXTRA_CTX
        self.captured = 0
        self.samples = []
        module = importlib.import_module("vllm_ascend.ops.triton.linearnorm.split_qkv_rmsnorm_rope")
        self.original = module.split_qkv_rmsnorm_rope_kernel
        module.split_qkv_rmsnorm_rope_kernel = self

    def __getitem__(self, grid):
        original_launch = self.original[grid]

        def run(*args, **kwargs):
            if len(args) != 27 or kwargs or args[8] != 1:
                return original_launch(*args, **kwargs)
            x, q, k, v, wq, bq, wk, bk = args[:8]
            pos, cos_sin = args[-2:]
            if (args[9:18] != (2048, 256, 2560, EPSILON, False, 128, 128, 64, False)
                    or args[21:24] != (16, 2, 18) or bq is not None or bk is not None):
                return original_launch(*args, **kwargs)
            if (x.shape != (1, 2560) or x.dtype != torch.bfloat16 or not x.is_contiguous()
                    or pos.shape != (1,) or pos.dtype != torch.int64
                    or cos_sin.shape[-1] != 128 or not cos_sin.is_contiguous()
                    or cos_sin.dtype != x.dtype or wq.dtype != x.dtype or wk.dtype != x.dtype):
                return original_launch(*args, **kwargs)
            launch(x, q, k, v, wq, wk, pos, cos_sin)
            if getattr(self.context, "capturing", False):
                self.captured += 1
                if self.captured in CAPTURE_SAMPLES:
                    self.samples.append((self.captured, x, q, k, v, wq, wk, pos, cos_sin))
        return run

    def verify(self):
        assert self.captured == 48 and len(self.samples) == 3, (self.rank, self.captured)
        samples = []
        for ordinal, x, q, k, v, wq, wk, pos, cos_sin in self.samples:
            cos_sin_row = cos_sin.index_select(0, pos).cpu()
            cpu_position = pos.cpu()
            assert 32768 <= int(cpu_position.item()) < 32896, (self.rank, cpu_position)
            want = reference(x.cpu(), wq.cpu(), wk.cpu(), cos_sin_row, torch.zeros_like(cpu_position))
            errors = []
            for result, expected in zip((q.cpu(), k.cpu(), v.cpu()), want):
                assert result.shape == expected.shape and torch.isfinite(result).all().item()
                y, ref = result.float(), expected.float()
                errors.append(((y - ref).norm() / ref.norm().clamp_min(1e-12)).item())
            assert max(errors) < 0.01 and errors[2] == 0, (self.rank, ordinal, errors)
            samples.append(dict(graph_layer_call=ordinal, position=int(cpu_position.item()),
                                q_l2=errors[0], k_l2=errors[1], v_l2=errors[2]))
        return dict(rank=self.rank, captured_calls=self.captured, checks=samples)
