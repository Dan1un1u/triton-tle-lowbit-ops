"""Export matched-device scratch diagnostics without absolute clocks, handles or tensor data."""
from __future__ import annotations
from argparse import ArgumentParser
import collections
import csv
from decimal import Decimal
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from bank_bench import CASES


def numbers(fields,mode):
    patterns={
        "PipeUtilization":"time|cycle|ratio",
        "L2Cache":"l2|cache|hit|miss",
        "Memory":"bw|access|bytes|bandwidth",
        "MemoryAccess":"l2|hbm|memory|main_mem|ddr|access|bytes|bw|throughput|count",
    }
    return [k for k in fields if re.match(r"(?i)(aic|aiv|l2|hbm|ddr)",k)
            and re.search(patterns[mode],k,re.I)]


def ns(x):
    n=Decimal(x.strip())*1000
    if not n.is_finite() or n!=int(n):
        raise ValueError("invalid device timestamp")
    return int(n)


def records(path,mode):
    with path.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        fields=numbers(reader.fieldnames,mode)
        data=sorted(reader,key=lambda x:ns(x["Start Time(us)"]))
    label=lambda r:r["Name"].split("__",1)[0]
    anchors=[i for i,r in enumerate(data) if label(r)=="_plan_clear"]
    seq=[(k,b,rep) for k in CASES for b in ("local","packed") for rep in range(4)]
    if len(anchors)!=len(seq):
        raise ValueError(f"need {len(seq)} replays, found {len(anchors)}")
    frames=[]
    extras=collections.Counter()
    for (k,b,rep),start,end in zip(seq,anchors,anchors[1:]+[len(data)]):
        base=ns(data[start]["Start Time(us)"])
        rows=[]
        for r in data[start:end]:
            key=label(r)
            if key.startswith("hcom_allReduce"):
                key="tp"
            elif key not in ("_plan_clear","moe_fold_tokens_0","grouped_live","moe_reclaim_front16_0",
                              "moe_decode_rows_512_0"):
                if not re.fullmatch("[a-zA-Z0-9_]{1,90}",key):
                    key="other"
                extras[key]+=1
            values=[]
            for col in fields:
                try:
                    v=float(r[col])
                except (ValueError,TypeError):
                    v=None
                values.append(v if v is not None and math.isfinite(v) else None)
            rows.append([key,ns(r["Start Time(us)"])-base,ns(r["Duration(us)"]),
                         int(r["Block Num"] or 0),values])
        counts=collections.Counter(r[0] for r in rows)
        if (counts["grouped_live"]!=4 or counts["moe_fold_tokens_0"]!=1 or
                counts["moe_reclaim_front16_0"]!=(3 if CASES[k][-1]=="front16" else 0) or
                counts["moe_decode_rows_512_0"]+counts["moe_reclaim_front16_0"]!=4 or
                counts["tp"]!=(4 if b=="packed" else 0)):
            raise ValueError(("unexpected measured stages",k,b,rep,dict(counts)))
        frames.append([k,b,rep,rows])
    return dict(raw=sha256(path.read_bytes()).hexdigest(),fields=fields,
                extra=dict(extras),runs=frames)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--layer",type=int,default=20)
    p.add_argument("--metrics",nargs="+",default=["L2Cache","Memory","MemoryAccess","PipeUtilization"])
    args=p.parse_args()
    meta=[json.loads((args.folder/f"micro{i}.json").read_bytes()) for i in range(2)]
    assert [d["rank"] for d in meta]==[0,1] and meta[0]["board"]==meta[1]["board"]
    result=dict(board=meta[0]["board"],layer=args.layer,
                source=sha256(Path(__file__).read_bytes()).hexdigest(),metrics={})
    for m in args.metrics:
        logs=[]
        for rank in (0,1):
            row=meta[rank]["records"][0]
            assert row["layer"]==args.layer and m in row["metrics"]
            folder=args.folder/f"trace{rank}-layer{args.layer}-{m}"
            path,=folder.rglob("kernel_details.csv")
            logs.append(records(path,m))
        assert logs[0]["fields"]==logs[1]["fields"] and logs[0]["raw"]!=logs[1]["raw"]
        result["metrics"][m]=logs
        print(m,logs[0]["fields"],logs[0]["extra"])
    with args.output.open("x") as f:
        json.dump(result,f,separators=(",",":"),allow_nan=False)
