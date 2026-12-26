"""Export the numeric audit fields only, never copy prompt or host info."""
import argparse
import json
import math
import re
from pathlib import Path

from evidence import ident, read


def screen(root):
    # Ablations can be non-finite by construction. Publish them as null.
    def finite(obj):
        if isinstance(obj,dict):
            return {k:finite(v) for k,v in obj.items()}
        if isinstance(obj,list):
            return [finite(v) for v in obj]
        if isinstance(obj,float) and not math.isfinite(obj):
            return None
        return obj
    def masked(obj):
        board=ident(obj.pop("uuid"))
        boards.add(board)
        return finite(dict(board=board,**obj))
    boards=set()
    results={"role":"Diagnostic screens only. Never use deletion controls as numerical candidates.",
             "panel":masked(read(root/"tile1/tile_results.json")),"matrix":{},"profiles":{}}
    for key,parts in [("ladder","ladder1/test"),("delete","joint1/test"),
                      ("ew_type","health1/test"),("slots","slots1/test"),("mixed","d4test")]:
        experiment=read(root/parts/"history.json")
        defs=experiment.pop("plans")
        experiment["macros"]={arm:dict(re.findall(r"#define (\w+) (\S+)",macro)) for arm,macro in defs.items()}
        for layer in ("144","191"):
            assert set(experiment[layer])==set(defs)|{"frozen"}
        result=masked(experiment)
        results["matrix"][key]=result
    for key,parts in [("frozen","waveref"),("fp","slots1/f3"),("all_int8","slots1/i4"),("four","d4qual")]:
        path=root/parts/"activity.json"
        info=read(path)
        results["profiles"][key]={}
        for wave,obj in info.items():
            assert obj["launches"]==12
            results["profiles"][key][wave]={unit:stats["medians"] for unit,stats in obj["traced_units"].items()}
    assert len(boards)==1
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    args.dest.write_text(json.dumps(screen(args.runs),ensure_ascii=False,indent=2,allow_nan=False)+"\n")
