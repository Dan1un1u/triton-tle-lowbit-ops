from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("pv_sparse_rows.xpu")))
def pv_fetch_rows(q,qs,pos,aq,steps,head_stride,token_stride,block):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("pv_sparse_rows.xpu")))
def pv_store_rows(scratch,pos,counts,out,block):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("pv_sparse_rows.xpu")))
def pv_build_mask(pos,masks,block):
    ...

@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("pv_sparse_rows.xpu")))
def pv_risk_bits(mass,peak,inverse,packed,low,block):
    ...
