"""Offline, assertion-enabled reproduction from anonymized P800 evidence."""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys

import numpy as np

from region_bank import E,read,packet,audit,conflicts
from common_engine import pack
from fit_clock import validate_item,digest
from time_bank import reference_sequence,consumer_counts
from consumer_waves import partition

C=Path(__file__).resolve().parent


def pilot():
    ledger=read(E/"consumer_bank.json")
    src=read(E/"consumer_costs.json")
    audit(src,read(E/"peak_envelope.json")["source"]["127"])
    ref=read(E/"prefix_live_local.json")["formal"]
    path=C/"region_inputs.json"
    opts=read(path)
    assert packet(ledger)==opts
    controls=pack(opts["active"])
    assert (np.asarray(controls,dtype=np.float32)==np.asarray(controls)).all()
    assert conflicts(ledger["tables"]["history"])["overlap_disagreement"]==0
    saved=read(E/"consumer_pilot.json")
    assert [o["index"] for o in saved]==[96,97,144,191]
    for row in saved:
        validate_item(row,opts,digest(path.read_bytes()),ref,pilot=True)
    for j in (96,144):
        descriptors=reference_sequence(j)
        assert consumer_counts(descriptors)==[[16,56]]*4
        a,b=partition(j)
        assert set(a).isdisjoint(b) and set(a+b)==set(range(512))
    return 4


def command(name):
    p=subprocess.run([sys.executable,"-B",str(C/f"{name}.py")],capture_output=True,
                     env={**os.environ,"PYTHONIOENCODING":"utf-8"})
    if p.returncode:
        sys.stderr.buffer.write(p.stderr)
        raise SystemExit(f"Evidence mismatch in {name}.py")
    print("PASS",name,flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--full",action="store_true",help="also re-enumerate every width vector")
    args=parser.parse_args()
    assert __debug__
    print("PILOT",pilot(),flush=True)
    if args.full:
        command("region_bank")
        command("relax")
    for script in ("fit_clock","traffic","gain_score","dense_intervals","fold_score","phase_score","ceiling","limits",
                   "reach","group_score","free_factors","confirmation","wave_score","engine_stats","fixed_repeat","paired_panel","page_score","float_control","held_score","starts"):
        command(script)
