"""Machine-readable operator screens. Never mix units or subtract independent medians."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import statistics as st


def timing(raw):
    assert raw["graph_replay_verified"]
    rows=raw["samples_us"]
    keys=list(rows)
    assert keys and all(len(v)==len(rows[keys[0]]) for v in rows.values())
    assert all(st.median(v)==raw["median_us"][n] for n,v in rows.items())
    return rows


def summarize(blocks):
    keys=[k for k in blocks[0] if all(k in b for b in blocks)]
    assert keys
    control=keys[0]
    counts=[len(b[control]) for b in blocks]
    res=dict(control=control,rounds=counts,sites=len(blocks),entries={})
    for k in keys:
        centers=[st.median(b[k]) for b in blocks]
        r=res["entries"][k]=dict(median_us=centers,mean_of_medians_us=st.fmean(centers))
        if k==control: continue
        d=[[x-y for x,y in zip(b[control],b[k],strict=True)] for b in blocks]
        r.update(pair_median_saved_us=[st.median(v) for v in d],
                 positive_pairs=sum(t>0 for v in d for t in v),
                 order_saved_us=[st.median(t for v in d for t in v[i::2]) for i in range(2)])
    return res


def walk(raw,path=()):
    if isinstance(raw,dict):
        if "samples_us" in raw and "median_us" in raw:
            data=timing(raw)
            if "us_per_layer" in raw:
                units={round(raw["median_us"][k]/v) for k,v in raw["us_per_layer"].items()}
                assert len(units)==1 and min(units)>0
                data={k:[t/min(units) for t in v] for k,v in data.items()}
            yield "/".join(path),data
        else:
            for name,v in raw.items(): yield from walk(v,path+(name,))


def extract(f):
    data=f.read_bytes()
    raw=json.loads(data)
    assert raw.get("complete") or raw.get("verified"),f
    compact=dict(sha256=sha256(data).hexdigest(),unit="us",study=raw.get("study",raw.get("commit",raw.get("source"))),
                 fixture=raw.get("index",raw.get("capture")),bus=raw["bus"])
    for k in ("library","so","code","layers","steps","batch","diagnostic","diagnostic_only",
              "reference","binaries","libraries","py","model_load","rates","fragments","alternative","controls",
              "accepted","inverse","rounding","compiler","target","knobs","col_gate","col_down",
              "selection_edge","gate_issue","down_issue","encoding","signed_inverse","wave_budget","wave_budget_calls","producer_modes","comparison"):
        if k in raw: compact[k]=raw[k]
    if "wave_budget" in raw:
        # The joint exit is bound outside binaries[p_duet]. Keep its
        # observed image, never synthesize a digest from the expected one.
        from ffn_budget import lab_request
        compact["norm"]=raw["norm"]
        lab_request(compact)
    by=defaultdict(list)
    if isinstance(raw.get("tests"),list) and raw["tests"]:
        checks={}
        for row in raw["tests"]:
            i=str(row["site"])
            checks[i]={k:row[k] for k in ("checks","errors","verified","timed_output_exact",
                           "alloc_bytes","first_use_s","load","post_probe_peak_bytes","tile_count",
                           "selection_bits") if k in row}
            for name,v in row.items():
                if isinstance(v,dict) and "limits" in v:
                    checks[i][name]={n:v[n] for n in ("limits","occupancy_in_asm","exact")}
            if "vendor" in row:
                obj=row["vendor"]
                checks[i]["vendor"]={k:obj[k] for k in ("solution","config","l2","boundary_binaries") if k in obj}
            if "norm_boundary" in row:
                o=row["norm_boundary"]
                checks[i]["norm"]=dict(restored_l2=o["restored_l2"],exact=o["exact"])
            for key,r in walk(row): by[key].append(r)
        compact["site_checks"]=checks
    else:
        for key,r in walk(raw): by[key].append(r)
        for k in ("checks","errors","valid"):
            if k in raw: compact[k]=raw[k]
    assert by
    compact["timing"]={k:summarize(rows) for k,rows in by.items()}
    return compact


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("file",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=extract(args.file)
    for k,items in data["timing"].items():
        print(k,{key:round(v["mean_of_medians_us"],3) for key,v in items["entries"].items()})
    if args.out:
        with args.out.open("x",encoding="utf-8") as out:
            out.write(json.dumps(data,allow_nan=False,indent=1)+"\n")
