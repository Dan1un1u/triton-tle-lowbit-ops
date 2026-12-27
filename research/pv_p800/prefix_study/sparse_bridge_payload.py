"""Two microbenchmark TLE payloads using the existing page statistics ABI."""
from pathlib import Path
import triton
import triton.language as tl
from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("bridge_live_sparse.xpu")))
def bridge_live_sparse(scores,qs,ks,vs,counts,ready,stats,masses,task,tile,scale,stride):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("bridge_live_first.xpu")))
def bridge_live_first(scores,qs,ks,vs,counts,ready,stats,masses,task,tile,scale,stride):
    ...


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("bridge_live_mapped.xpu")))
def bridge_live_mapped(scores,qs,ks,vs,counts,ready,stats,masses,task,tile,scale,stride):
    ...
