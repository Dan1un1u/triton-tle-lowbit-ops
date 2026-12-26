"""Measure additional PV error on frozen layer inputs, disjoint from the 384 examples."""
import gzip
import json
import sys
from pathlib import Path
import math
from audit import paired


def aggregate(report,extra):
    baseline=paired(report)
    scans=baseline["layers"].copy()
    guards=baseline.get("fp_layers",[]).copy()
    ids=set(Path(__file__).with_name("request_ids.txt").read_text().splitlines())
    seen=set()
    raw=extra.read_bytes()
    if extra.suffix==".gz":
        raw=gzip.decompress(raw)
    for row in map(json.loads,raw.splitlines()):
        sig=row["input_hash"]
        assert sig not in ids and sig not in seen
        seen.add(sig)
        pv=row["pv"]
        assert pv["hashes"]==baseline["candidate_example"]["pv"]["hashes"]
        assert pv["used"]==baseline["candidate_example"]["pv"]["used"]
        assert pv["active"] and set(pv["scan"])=={"16384","24576","32768"}
        for ctx,pairs in pv["scan"].items():
            ids_now=pv["used"][ctx]
            assert len(ids_now)==len(pairs)
            l2={i:math.sqrt(x/y) for i,(x,y) in zip(ids_now,pairs)}
            overall=math.sqrt(sum(x for x,y in pairs)/sum(y for x,y in pairs))
            scans.append(dict(context=int(ctx),input_hash=sig,squared_norms=pairs,l2=l2,overall=overall))
        if guards:
            assert pv["fp_hashes"]==baseline["candidate_example"]["pv"]["fp_hashes"]
            assert pv["fp_used"]==baseline["candidate_example"]["pv"]["fp_used"]
            for ctx,pairs in pv["fp_scan"].items():
                ids_now=pv["fp_used"][ctx]
                assert len(ids_now)==len(pairs)
                l2={i:math.sqrt(x/y) for i,(x,y) in zip(ids_now,pairs)}
                guards.append(dict(context=int(ctx),input_hash=sig,squared_norms=pairs,l2=l2,
                              overall=math.sqrt(sum(x for x,y in pairs)/sum(y for x,y in pairs))))
    peaks={}
    for scan in scans:
        for layer,value in scan["l2"].items():
            peaks[layer]=max(peaks.get(layer,0),value)
    def total(rows):
        return math.sqrt(sum(x for r in rows for x,y in r["squared_norms"])/
                         sum(y for r in rows for x,y in r["squared_norms"]))
    extra={}
    if guards:
        assert sum(len(r["l2"]) for r in scans+guards)==(len(seen)+1)*192
        extra=dict(all_overall=total(scans+guards),guard_overall=total(guards),
                   guard_peak=max(max(r["l2"].values()) for r in guards),guard_scans=guards)
    return dict(samples=len(seen)+1,active_overall=total(scans),active_layer_peaks=peaks,**extra,
                active_chunk_total={c:total([r for r in scans if r["context"]==c]) for c in (16384,24576,32768)},
                scans=scans[3:])


if __name__=="__main__":
    data=aggregate(Path(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(data,indent=2,allow_nan=False))
    print(data["samples"],data["active_overall"],data["active_chunk_total"])
    print(sorted(data["active_layer_peaks"].items(),key=lambda kv:-kv[1])[:16])
