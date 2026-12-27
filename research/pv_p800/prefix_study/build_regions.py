"""The loop body is byte-identical. Only the outer span becomes an argument."""
from pathlib import Path
import sys
from prefix_flow import once


def sweep(code):
    raw=once(code,"void vector_order_regions(","void sweep_regions(")
    raw=once(raw,"int block, int bin_count) {","int block, int bin_count, int regions_per_block) {")
    raw=once(raw,"    constexpr int regions_per_block = 8;\n","")
    assert code[code.index("    union KeyBuffer"):]==raw[raw.index("    union KeyBuffer"):]
    return raw


if __name__=="__main__":
    folder=Path(sys.argv[1])
    (folder/"sweep_regions.xpu").write_text(sweep((folder/"cohort_vector.xpu").read_text()))
