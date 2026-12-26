"""Repeat a graph comparison across the real activation snapshots on one device."""
from pathlib import Path
import sys
import argparse
import gc

import trial

p=argparse.ArgumentParser()
p.add_argument("build")
p.add_argument("prefix")
p.add_argument("--cases",default="23x16384,23x24576,23x32768,0x32768,47x32768")
a,opts=p.parse_known_args()
for case in a.cases.split(","):
    layer,ctx=case.split("x")
    path=f"{a.prefix}-{case}.json"
    if Path(path).exists():
        raise ValueError(f"Refusing to replace {path}")
    sys.argv = ["trial.py",a.build,path,"--layer",layer,"--context",ctx,*opts]
    trial.main()
    gc.collect()
