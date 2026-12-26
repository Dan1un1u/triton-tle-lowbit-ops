"""Retest causal-mask selection with the alternative dispatch switch in a fresh cache."""
import os
from pathlib import Path
import runpy
import sys

if __name__=="__main__":
    mode=sys.argv[1]
    assert mode in {"0","1"}
    dest=Path.cwd()/("per-op-"+mode)
    dest.mkdir(exist_ok=False)
    os.environ.update(TRITONXPU_PER_OP_DECISION=mode,TRITON_CACHE_DIR=str(dest/"cache"))
    script=Path(__file__).resolve().with_name("selection_trial.py")
    os.chdir(dest)
    runpy.run_path(str(script),run_name="__main__")
