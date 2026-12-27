"""Generate separate static 64-task and variable-argument TLE entrypoints."""
import sys
from pathlib import Path
from build_regions import sweep
from guard_work import change
from prefix_flow import once

def build(folder):
    order=(folder/"cohort_vector.xpu").read_text()
    guard=(folder/"prefill_vector_guard.xpu").read_text()
    assert order.count("regions_per_block = 8;")==1 and "stripe<8;" in guard
    (folder/"sweep_regions.xpu").write_text(sweep(order))
    (folder/"sweep_guard.xpu").write_text(change(guard))
    (folder/"static64_order.xpu").write_text(
        once(order,"vector_order_regions(","order64(").replace("regions_per_block = 8;","regions_per_block = 64;"))
    code=change(guard,64)
    (folder/"static64_check.xpu").write_text(once(code[:code.index('extern "C" __device__ void merge_vector_guard')],
                                                   "prefill_vector_guard(","check64("))

if __name__=="__main__":
    build(Path(sys.argv[1]))
