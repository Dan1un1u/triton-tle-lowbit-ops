"""P800 native BF16 Q/K head norm and NeoX rotary for one Decode token."""
import torch
import triton
import triton.language as tl
from triton.experimental import tle

from . import decode_qk_norm_rope_entries as entries


@triton.jit
def _decode_qk_norm_rope(qkv, q_weight, k_weight, cos_sin, positions, output,
                         Q_EPS: tl.constexpr, K_EPS: tl.constexpr):
    tle.raw.call(entries.p800_decode_qk_norm_rope, (
        qkv, q_weight, k_weight, cos_sin, positions, output,
        tl.full((), Q_EPS, tl.float32), tl.full((), K_EPS, tl.float32),
    ))


def decode_qk_norm_rope(qkv, q_weight, k_weight, cos_sin, positions, q_eps, k_eps):
    # The caller verifies the Qwen3 attention geometry before its projection.
    output = torch.empty((1, 4608), dtype=qkv.dtype, device=qkv.device)
    _decode_qk_norm_rope[(1,)](
        qkv, q_weight, k_weight, cos_sin, positions, output, q_eps, k_eps,
        enable_fp_fusion=False,
    )
    return output.split((4096, 512), dim=-1)
