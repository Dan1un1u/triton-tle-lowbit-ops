from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("quantize_decode_qkv_native.xpu")))
def quantize_decode_qkv_native(query, key, value, slot, qc, qs, kc, ks, vc, vs,
                               task, tile, q_stride, k_stride, v_stride, capacity,
                               kcp, ksp, vcp, vsp, k_head_major, v_head_major):
    ...
