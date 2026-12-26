"""Secondary two-arm natural evaluation. Kept apart from the official board and table."""
import argparse
from pathlib import Path

from stage_results import ledger, summarize, write

PRIMARY = ("bound","sat192")


def check(inputs, evaluation):
    assert tuple(inputs["sources"]) == PRIMARY
    assert len({s["board"] for s in inputs["sources"].values()}) == 1
    assert len({s["version"] for s in inputs["sources"].values()}) == 1
    left, right = inputs["sources"].values()
    assert left["k640"] != right["k640"]
    assert left["pv_dispatch"] == right["pv_dispatch"]
    assert [s["meta"] for s in inputs["observations"]] == [s["meta"] for s in evaluation["observations"]]
    return summarize(inputs, primary=PRIMARY)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("dest",type=Path)
    p.add_argument("control",type=Path)
    p.add_argument("variant",type=Path)
    args=p.parse_args()
    import json
    audit=ledger(zip(PRIMARY,[args.control,args.variant]))
    summary=check(audit,json.loads((args.dest/"stage_ledger.json").read_bytes()))
    write(args.dest/"p192_dev.json",dict(ledger=audit,summary=summary))
    print(summary["paired"]["sat192_vs_bound"]["macro"])
