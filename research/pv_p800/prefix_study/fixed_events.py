"""Retain per-block events in the independent 32K nine-pair tests.

The four prefill period measurements are ordered. Their sample medians
need not sum to the median Prefill duration. None of these device events
is a new independent short request.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from score_lengths import FORCED,METRICS


def measure(folder):
    formal=json.loads((folder/"fixed.json").read_bytes())["formal"]
    source=(folder/"run/results/split-decode-query-scales-fused.json").read_bytes()
    doc=json.loads(source)
    assert doc["completed"] and len(doc["samples"])==18
    assert doc["effective_graph_mode"]==formal["mode"]=="FULL_DECODE_ONLY"
    assert sha256(doc["device_uuid"].encode()).hexdigest()[:12]==formal["board"]
    data=[]
    fallback=[]
    for a in doc["samples"]:
        if a["projection_arm"]!="candidate":
            continue
        assert a["round"]==len(data) and a["output_token_sha256"]==FORCED
        assert [a[k] for k in METRICS]==formal["seconds"][len(data)]
        assert a["audit"]["graph_replays"]==127
        assert [v[:2] for v in a["phase_event_ms"]]==[[f"P{i}",8192] for i in range(1,5)]+[["D",127]]
        data.append([v[2] for v in a["phase_event_ms"]])
        alert=a["audit"]["portable_prefill_dispatch"]
        copy=a["prefill_repair_copy"]
        calls=[alert.get("prefill_compact_fallback_"+str(k),0) for k in (8192,16384,24576,32768)]
        assert calls==[copy["calls"].get(str(k),0) for k in (8192,16384,24576,32768)]
        fallback.append(dict(layers=calls,
            windows=[copy["windows"].get(str(k),0) for k in (8192,16384,24576,32768)],
            tiles=[alert.get("prefill_repaired_tiles_"+str(k),0) for k in (8192,16384,24576,32768)]))
    assert len(data)==9
    return dict(board=formal["board"],raw=sha256(source).hexdigest(),seconds=formal["seconds"],
                events_ms=data,repairs=fallback,medians_ms=list(map(median,zip(*data))))


def verify(d,forms):
    assert set(d)==set(forms)
    assert len({v["board"] for v in d.values()})==1
    for name,v in d.items():
        assert v["board"]==forms[name]["board"]
        assert v["seconds"]==forms[name]["seconds"]
        assert len(v["events_ms"])==9 and len(v["raw"])==64
        assert len(v["repairs"])==9
        for r in v["repairs"]:
            assert all(len(r[name])==4 for name in ("layers","windows","tiles"))
            for a,b,c in zip(r["layers"],r["windows"],r["tiles"]):
                assert 0<=a<=b<=c and a<=48
        for j,key in enumerate((8192,16384,24576,32768)):
            assert median(r["windows"][j] for r in v["repairs"])==forms[name]["repairs_median"][str(key)]
        for row in v["events_ms"]:
            assert len(row)==5 and all(math.isfinite(q) and q>0 for q in row)
        assert v["medians_ms"]==list(map(median,zip(*v["events_ms"])))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("out",type=Path)
    a.add_argument("inputs",nargs="+")
    opt=a.parse_args()
    assert __debug__
    d={}
    base={}
    for s in opt.inputs:
        k,name=s.split("=",1)
        folder=Path(name)
        assert k not in d
        d[k]=measure(folder)
        base[k]=json.loads((folder/"fixed.json").read_bytes())["formal"]
    verify(d,base)
    opt.out.write_bytes((json.dumps(d,allow_nan=False,indent=2)+"\n").encode())
