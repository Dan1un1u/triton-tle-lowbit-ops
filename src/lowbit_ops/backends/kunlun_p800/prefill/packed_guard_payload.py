from pathlib import Path

from triton.experimental import tle


@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("prefill_packed_guard.xpu")))
def prefill_packed_guard(mass,forward,peak,parts,lower,block):
    ...


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("prefill_packed_guard.xpu")))
def merge_packed_guard(parts, flags, group):
    ...
