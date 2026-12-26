from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("prefill_vector_guard.xpu")))
def prefill_vector_guard(mass,forward,peak,parts,lower,block):
    ...


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("prefill_vector_guard.xpu")))
def merge_vector_guard(parts, flags, group):
    ...


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("prefill_vector_guard.xpu")))
def prefill_head_guard(mass,forward,peak,flags,lower,block):
    ...
