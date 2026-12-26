"""Portable evidence from the layout, HBM payload and sparse-repair A/Bs.

All input folders are experiment paths. Do not copy live tensors or device
metadata. Full two-arm V runs check all before/after operands in release_test.
"""
from pathlib import Path
from statistics import median
from argparse import ArgumentParser
import json

from evidence import read, ident


def compiler(layout,chain,selector):
    cp=read(layout/"copy-report.json")
    data=read(layout/"compare.json")
    middle=read(chain/"chain.json")
    select=read(selector/"select.json")
    assert cp["board"]==middle["board"]==ident(data.pop("uuid"))
    for k in ("linear","bracket","bits","affine"):
        assert cp["items"][k]["exact"]==24*64*128
    for op in ("qk","pv"):
        report=data[op]["report"]
        for name in ("native","linear","banks"):
            assert report[name]["finite"]==report[name]["n"] and report[name]["roundtrip_mismatch"]==0
        assert report["dot"]["finite"]<report["dot"]["n"]
    for key,row in middle["cases"].items():
        assert row["guard_elements"]==16384
        assert row["sdnn"] and bool(row["ops"].get("mm",0))==(key.startswith("dot"))
        if key.endswith("_0"):
            assert row["equal"]==row["total"]
    case=select["rows"]
    for layout in ("linear","banks"):
        items=[case[mode+"_"+layout] for mode in ("default","off","on","disabled")]
        assert [x["sdnn"] for x in items]==[False,False,True,True]
        assert all(x["cores"]==64 and x["elements"]==196608 for x in items)
        assert items[0]["elf_hash"]==items[1]["elf_hash"]
        assert items[0]["source_hash"]==items[1]["source_hash"]==items[2]["source_hash"]
        assert all(x["guard_elements"]==16384 for x in items)
        assert all(not ({"mm","mm_acc"} & set(x["operations"])) for x in items)
        assert all(x["exact"]==196608 for x in items[:2])
        print(layout,[(x["written"],x["exact"]) for x in items])
    assert select["source_selector"]
    return dict(dot_and_copy=data,pure_copy=cp,control_flow=middle,sdnn=select)


def bandwidth(path):
    raw=read(path)
    assert set(map(int,raw["rows"]))==set(range(96,192))
    result={}
    for lo in (96,144):
        sample=[raw["rows"][str(i)] for i in range(lo, lo+48)]
        n=0
        for row in sample:
            assert row["exact_before_after"]
            assert all(len(x["samples_ms"])==9 and median(x["samples_ms"])==x["ms"]
                       for x in row["timing"].values())
            count=sum((int(v)>>(0 if lo==96 else 12))&63 for v in row["control"])
            assert row["preconverted"]==count
            n+=count
        def condense(items):
            base=sum(x["timing"]["pinned"]["ms"] for x in items)
            test=sum(x["timing"]["packed"]["ms"] for x in items)
            delta=[sum(x["timing"]["pinned"]["samples_ms"][j]-x["timing"]["packed"]["samples_ms"][j]
                       for x in items) for j in range(9)]
            return dict(pinned_ms=base,packed_ms=test,saved_ms=base-test,layers=len(items),by_round_ms=delta)
        m=condense(sample)
        # Each KV head serves 56 paired and 16 single tasks, one V panel per
        # task. The different K lengths do not affect a complete V tile.
        m.update(active=condense([x for x in sample if x["preconverted"]]),
                 placebo=condense([x for x in sample if not x["preconverted"]]),
                 panels=n,requested_bytes_saved=n*72*640*160)
        result[8192*(lo//48+1)]=m
        print("V",n,m["requested_bytes_saved"],m["saved_ms"],m["placebo"]["saved_ms"])
    return dict(scope="main kernels only, V encoding excluded",results=result,raw=raw)


def repair(path):
    data=read(path)
    assert data["pre"]==3 and not data["inline"]
    results={}
    for i in (47,95,143,191):
        for n in (1,8,13,31,32,96):
            record=data["data"][f"{i}-{n}"]
            times=record["timing"]
            assert all(len(t["samples_ms"])==9 and median(t["samples_ms"])==t["ms"] for t in times.values())
            before=times["control"]["ms"]
            after=times["D128"]["ms"]
            diff=record["differences"]["D128"]
            assert diff["rows"]==n*128 and 0<=diff["l2"]<.001
            results[f"{i}-{n}"]=dict(ms=[before,after],speedup=before/after,l2=diff["l2"])
    print("Guard",len(results),min(r["speedup"] for r in results.values()),max(r["l2"] for r in results.values()))
    return dict(scope="all outputs, synthetic tile indices from real layers",results=results,raw=data)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--compiler",nargs=3,type=Path,metavar=("LAYOUT","CHAIN","SELECTOR"))
    p.add_argument("--v",type=Path)
    p.add_argument("--repair",type=Path)
    args=p.parse_args()
    if args.compiler:
        data=compiler(*args.compiler)
    elif args.v:
        data=bandwidth(args.v)
    else:
        data=repair(args.repair)
    text=json.dumps(data,allow_nan=False,separators=(",",":"))
    assert not any(x in text for x in ("/data/","GPU-","/root/"))
    args.out.write_bytes((text+"\n").encode())
