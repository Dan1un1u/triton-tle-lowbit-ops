"""Native offsets for a fixed capacity. The logical length remains dynamic."""
from pathlib import Path
from triton.experimental import tle


@tle.raw.dialect("xpu3", file=str(Path(__file__).with_name("active_word_plan.xpu")))
def encode_live_offsets(counts,words,task):
    ...
