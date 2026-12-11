from pathlib import Path
from triton.experimental import tle

@tle.raw.dialect("xpu3",file=str(Path(__file__).with_name("page_counts_native.xpu")))
def decode_page_counts_native(page_ids,lengths,count,task,logical_pages,physical_pages):
    ...
