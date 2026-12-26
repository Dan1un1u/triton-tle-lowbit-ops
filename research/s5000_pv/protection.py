"""Select conservative FP16 layers from a development scan before scoring."""
import argparse
from pathlib import Path
import json

DEFAULT=(0,4,14,22,23,24,25)
TARGET=.005


def select(report):
    assert report["samples"]==13 and len(report["scans"])==36
    assert set(map(int,report["active_layer_peaks"]))==set(range(48))-set(DEFAULT)
    heldout=set(Path(__file__).with_name("request_ids.txt").read_text().splitlines())
    ids=sorted({x["input_hash"] for x in report["scans"]+report["guard_scans"]})
    assert not heldout.intersection(ids) and len(ids)==13
    extra=sorted(int(i) for i,v in report["active_layer_peaks"].items() if v>TARGET)
    protected=sorted(list(DEFAULT)+extra)
    return dict(threshold=TARGET,base=list(DEFAULT),extra=extra,protected=protected,
                development_inputs=ids,fp8_calls=(48-len(protected))*3)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scan",type=Path,default=Path(__file__).with_name("evidence")/"mdl17-scan.json")
    p.add_argument("--json",type=Path)
    args=p.parse_args()
    s=select(json.loads(args.scan.read_bytes()))
    if args.json:
        args.json.write_bytes((json.dumps(s,indent=2)+"\n").encode())
    print(*s["protected"])
