"""Emit unmodified backend dumps in a new isolated cache. Use via lab.sh.

    bash "$L" run "$D" dump_masks.py selector-v1 >"$log" 2>&1
Keep proprietary compiler dumps private; the paper record uses IR counts only.
"""
import os
from pathlib import Path
import sys

if __name__=="__main__":
    if len(sys.argv)!=2 or not sys.argv[1].replace("-","").isalnum():
        raise ValueError("Supply a fresh local folder name")
    folder=Path.cwd()/sys.argv[1]
    folder.mkdir(exist_ok=False)
    os.chdir(folder)
    os.environ.update(TRITON_CACHE_DIR=str(folder/"cache"),
                      TRITON_DUMP_DIR=str(folder/"dumps"),
                      TRITON_KERNEL_DUMP="1",MLIR_ENABLE_DUMP="1",
                      TRITON_ALWAYS_COMPILE="1")
    import json
    from selection_trial import run,simple,marked
    report={}
    for fn,name,policy in ((simple,"off",False),(simple,"on",True),
                           (marked,"comment",None)):
        print("MASK_DUMP_BEGIN",name,flush=True)
        run(fn,name,policy,report.setdefault(name,{}))
        print("MASK_DUMP_END",name,flush=True)
    Path("routes.json").write_text(json.dumps(report,allow_nan=False))
