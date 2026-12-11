from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("decode_qk_norm_rope.xpu")))
def p800_decode_qk_norm_rope(qkv, q_weight, k_weight, cos_sin, positions, output, q_eps, k_eps):
    ...
