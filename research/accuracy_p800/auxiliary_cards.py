"""On the P800 host, check devices and binary provenance without exporting IDs."""
import hashlib
import json
from pathlib import Path
import sys

from export import BINARIES,STEM,load


def check(anchor):
    build=load(anchor/"k640-build.json")
    assert all(build[k]==v for k,v in BINARIES.items())
    status=load(anchor/f"{STEM}.json")
    card=status["144"]["device_uuid"]
    assert card
    for case in ("144","191"):
        state=status[case]
        assert state["passed"] and state["finite"] and state["verified_full_writes"]
        assert state["independently_checked_guard"] and state["device_uuid"]==card
        assert state["context"]==32768 and state["binary_sha256"][STEM]==BINARIES["binary"]
        assert state["pytorch"]["l2"]<.01 and state["pytorch"]["checked_values"]==33554432
    return card


def verify(root,primary):
    used={check(primary)}
    hashes={}
    for group in ("a1","a2","aw"):
        folder=root/group
        card=check(folder/"anchor")
        assert card not in used
        used.add(card)
        manifest=folder/"export/runs.json"
        meta=load(manifest)
        assert meta["same_physical_device"]
        assert set(meta["runs"])=={group+a for a in ("AhHKkB" if group=="aw" else "PILGVSWQ")}
        for name,row in meta["runs"].items():
            private=load(folder/name/"results/study.json")
            assert private["device_uuid"]==card and private["completed"]
            assert private["config"]==row["config"] and len(private["samples"])==row["n"]
        hashes[group]=hashlib.sha256(manifest.read_bytes()).hexdigest()
    return dict(distinct_cards=len(used),all_tail_checks=True,sha256=hashes)


if __name__=="__main__":
    assert __debug__
    root=Path(sys.argv[1])
    out=verify(root,Path(sys.argv[2]))
    with (root/"auxiliary_cards.json").open("x") as f:
        json.dump(out,f,indent=2)
        f.write("\n")
