from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("decode_attention_o_quant.xpu")))
def merge_and_encode_o(partial, output, codes, scale):
    ...
