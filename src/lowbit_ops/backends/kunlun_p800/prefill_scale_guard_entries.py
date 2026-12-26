from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("prefill_scale_guard.xpu")))
def p800_scale_chunk_bits(q, k, v, max_chunk, invalid_chunk, task, qn, kn, vn, nq, nk, tile):
    ...


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("prefill_scale_guard.xpu")))
def p800_scale_mask_bits(peak, invalid, result, nq, nk, nv):
    ...




@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("prefill_scale_guard.xpu")))
def p800_scale_and_prefix(q, k, v, max_chunk, invalid_chunk, task, qn, kn, vn, nq, nk, tile, values, gains):
    ...
