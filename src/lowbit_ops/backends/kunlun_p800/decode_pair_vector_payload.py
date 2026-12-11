from pathlib import Path
from triton.experimental import tle

@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("decode_pair_vector_raw.xpu")))
def decode_pair_vector_raw(scores,qs,ks,vs,visits,ready,peaks,masses,task,tile,scale,stride):
    ...
