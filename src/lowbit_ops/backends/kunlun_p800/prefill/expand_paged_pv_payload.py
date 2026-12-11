from pathlib import Path
from triton.experimental import tle

@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("expand_paged_pv_tle.xpu")))
def expand_paged_pv_native(ks,vs,vc,ko,vo,reference,history,causal,physical,logical,
                           active,padded,start,k_stride,v_stride,c_stride):
    ...


