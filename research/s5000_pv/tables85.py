"""Compact, editable tables for the separate-engine verification.

Review the numerical receipts with close85.py --extras before export. There is no
speed column for the compatibility arm. It shares tasks but not the formal GPU.
"""
import argparse
import csv
from io import StringIO
from pathlib import Path

from close85 import BUNDLE, REVERSE, load
from export44 import ARM, PHASES, SCORE, TIME, titles, triple


def rows(data,aux=None):
    speed=[["卡号","用途","基准","候选","题数","阶段",*titles("基准 ms"),*titles("候选 ms"),
            *titles("净省 ms"),*titles("加速比"),"候选更快对数"]]
    scores=[["卡号","用途","基准","候选","题数","指标",*titles("基准 %"),
             *titles("候选 %"),*titles("候选减基准 百分点")]]
    band=data["results"]
    assert band["n"]==384
    gpu,={v["gpu"] for v in band["metadata"].values()}
    cand=band["arms"]["candidate"]
    names=("bf16","frozen","matched")
    purpose="独立引擎"
    if "excluded" in data:
        assert data["excluded"]==["frozen","fp16-pv"] and set(band["arms"])=={"candidate","bf16"}
        names=("bf16",)
        purpose="补充，仅已完成的两臂"
    else:
        assert set(band["arms"])=={"candidate",*names}
    for name in names:
        z=band["comparisons"]["candidate vs "+name]
        base=band["arms"][name]
        for i,when in enumerate(TIME):
            b,c=(m["ms"][when] for m in (base,cand))
            assert abs(b["mean"]/c["mean"]-z["speedup"]["mean"][i])<1e-8
            speed.append([gpu,purpose,ARM[name],ARM["candidate"],band["n"],PHASES[i],
                          *triple(b),*triple(c),*triple(z["saved_ms"],i),*triple(z["speedup"],i),
                          z["wins"][i]])
        for k,metric in SCORE.items():
            n=band["groups"].get(k.split("_")[0],band["n"])
            scores.append([gpu,purpose,ARM[name],ARM["candidate"],n,metric,*triple(base["quality"][k]),
                           *triple(cand["quality"][k]),*triple(z["quality_delta_pp"][k])])
    if aux is None:
        return {"latency":speed,"quality":scores}
    control=aux["quality"]
    assert control["quality_only"] and not control["native"]
    assert band["n"]==control["n"] and band["groups"]==control["groups"]
    for k,metric in SCORE.items():
        n=control["groups"].get(k.split("_")[0],control["n"])
        scores.append([control["gpu"],"诊断，另卡同题配对","兼容 INT8（非原生）",ARM["candidate"],n,metric,
                       *triple(control["quality"]["compat"][k]),*triple(control["quality"]["candidate"][k]),
                       *triple(control["vs_compat_pp"]["candidate"][k])])
    return {"latency":speed,"quality":scores}


def export(folder,check=False):
    if not __debug__:
        raise RuntimeError("Assertions required")
    tables=rows(load(REVERSE/"close85.json"))
    supplementary=rows(load(BUNDLE/"pair85.json"),load(BUNDLE/"diagnostics.json"))
    for name,table in supplementary.items():
        assert tables[name][0]==table[0]
        tables[name].extend(table[1:])
    for r in tables["quality"][1:]:
        assert abs(r[9]-r[6]-r[12])<1e-5
    if not check:
        folder.mkdir(exist_ok=False)
    for name,table in tables.items():
        assert all(len(r)==len(table[0]) for r in table)
        out=folder/(name+".csv")
        text=StringIO(newline="")
        csv.writer(text,lineterminator="\n").writerows(table)
        data=text.getvalue().encode("utf-8-sig")
        if check:
            assert out.read_bytes()==data
        else:
            with out.open("xb") as f:
                f.write(data)
        print(name,len(table)-1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    export(a.folder,a.check)
