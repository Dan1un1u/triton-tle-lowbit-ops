"""Evaluation-only zero budget. No other flag or binary is changed."""
import runpy
import sys
import pv_features

assert sys.argv[1] in ("check_k640_pv_schedule.py", "attention_boundary.py")
assert pv_features.POLICY == 29
pv_features.POLICY = 24
assert not any(any(row) for row in pv_features.budget_matrix(24))
print("ZERO_PV_TABLE", flush=True)
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
