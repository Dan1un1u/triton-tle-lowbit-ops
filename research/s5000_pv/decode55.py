"""Secondary Decode diagnostics. All prompts remain in the primary endpoint.

Display same-token and order strata. Subgroups defined by the generated
response are post-treatment and must not be used for the headline ratio.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from stage35 import validate


def compare(a,b,section="stage"):
    # positive delta = candidate takes longer.
    h,rows=validate(a,section)
    meta,base=validate(b,section)
    assert h["gpu"]==meta["gpu"] and h["count"]==meta["count"]
    assert all(x["input_hash"]==y["input_hash"] for x,y in zip(rows,base))
    for g in (rows,base):
        assert all(x["worker"]["graph_replays"]==127 for x in g)
    delta=np.array([1000*(x["decode_s"]-y["decode_s"]) for x,y in zip(rows,base)])
    same=np.array([x["output_hash"]==y["output_hash"] for x,y in zip(rows,base)])
    active=np.ones(len(rows),dtype=bool)
    def metrics(sel):
        v=delta[sel]
        if not len(v):
            return None
        return dict(n=len(v),mean_extra_ms=float(v.mean()),median_extra_ms=float(np.median(v)),
                    p05_ms=float(np.quantile(v,.05)),p95_ms=float(np.quantile(v,.95)),
                    net_us_per_token=float(1000*v.mean()/127))
    out=dict(card=h["gpu"],candidate=h["sha256"],baseline=meta["sha256"],
             all=metrics(active),identical=metrics(same),different=metrics(~same))
    if all("pair_position" in r for r in rows+base):
        pos=np.array([x["pair_position"] for x in rows])
        oth=np.array([x["pair_position"] for x in base])
        assert np.all(pos!=oth)
        out.update(by_position={str(j):metrics(pos==j) for j in range(int(pos.max())+1)},
                   earlier=metrics(pos<oth),later=metrics(pos>oth))
    return out


PAIRS={
    "main_previous":("stage44","stage44-previous"),
    "main_matched":("stage44","stage44-matched"),
    "main_frozen":("stage44","fr31"),
    "paired3":("replica44-paired","replica44-paired-frozen"),
    "paired5":("adj44","adj44-frozen"),
    "buffer":("same52","same52-previous"),
    "extra":("xcand44","xfrozen44","extended44"),
}


def analyze(folder,pairs=PAIRS):
    def path(key):
        return folder/(key+".jsonl.gz")
    return {label:compare(path(a),path(b),*more)for label,(a,b,*more) in pairs.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--evidence",type=Path,default=Path(__file__).parent/"evidence")
    args=p.parse_args()
    doc=analyze(args.evidence)
    args.file.write_bytes((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
    for name,d in doc.items():
        print(name,d["all"]["n"],d["all"]["mean_extra_ms"])
