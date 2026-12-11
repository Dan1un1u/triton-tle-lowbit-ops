from pathlib import Path
from triton.experimental import tle

@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("expand_paged_kv_tle.xpu")))
def expand_paged_kv_native(ks,vs,vc,ko,vo,v,h,c,physical,logical,active,padded,start,
                           ks_stride,vs_stride,code_stride,kc,kr,kc_stride):
    ...


