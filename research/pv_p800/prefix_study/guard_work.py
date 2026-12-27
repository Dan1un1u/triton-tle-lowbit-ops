"""Remap only the 512 independent guard tasks in the production TLE entry."""
from pathlib import Path
import sys
from prefix_flow import once


def change(code,rows=None):
    """Keep the eight flags per task even when scheduling 64 tasks per group."""
    if rows is None:
        code=once(code,"void prefill_vector_guard(","void sweep_guard(")
        code=once(code,"float low_bound, int block) {","float low_bound, int block, int tasks) {")
        code=code[:code.index('extern "C" __device__ void merge_vector_guard')]
    else:
        assert rows in (8,16,32,64,128)
    tasks=str(rows or "tasks")
    code=once(code,"stripe=core_id();stripe<8;","stripe=core_id();stripe<"+tasks+";")
    return once(code,"const int task=block*8+stripe;","const int task=block*"+tasks+"+stripe;")


if __name__=="__main__":
    path=Path(sys.argv[1])
    (path/"sweep_guard.xpu").write_text(change((path/"prefill_vector_guard.xpu").read_text()))
