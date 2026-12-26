"""Cost interaction and directional sensitivity. No input data or raw traces exported."""
import argparse
import json
from pathlib import Path

from evidence import ident, read
from pair_evidence import time_ms, pairing


def interpolation(root):
    ew=read(root/"ew32/ew32.json")
    assert len(ew["items"])==5
    for r in ew["items"].values():
        assert r["size"]==40960 and r["readout"]==r["device_max"]
        assert not r["variants"]["separate"]["different"]
    return ew


def cross(root):
    grid=read(root/"axisgrid/test/history.json")
    assert grid["diagnostic"]
    sha=grid["binary_sha256"]
    cfg={name:{line.split()[1]:line.split()[2] for line in full.splitlines()
              if line.startswith("#define ")} for name,full in grid["plans"].items()}
    assert set(cfg)==set(sha)-{"frozen"}
    common={k:v for k,v in cfg["e1_fp"].items() if k not in ("PV_TYPE","PV_FIRST","PV_COUNT")}
    result=dict(board=ident(grid["uuid"]),common=common,binary=sha,rows={})
    for index in ("144","191"):
        times={}
        rows=result["rows"][index]=dict(arms={})
        for plan,info in grid[index].items():
            if plan!="frozen":
                ew,coverage=plan.split("_")
                first,n={"fp":(64,0),"int4pan":(1,4),"int24":(1,24),"interior":(1,0)}[coverage]
                assert cfg[plan]==dict(common,PV_TYPE=ew[-1],PV_FIRST=str(first),PV_COUNT=str(n))
            assert not any(info["unwritten"].values())
            times[plan]=time_ms(info)
            rows["arms"][plan]=dict(ms=times[plan],raw_bad_mass=info["mass"]["bad"],
                raw_bad_peak=info["peak"]["bad"],flagged=info["fallback_tiles"])
            if index=="144":
                assert not info["mass"]["bad"] and not info["peak"]["bad"] and not info["fallback_tiles"]
        rows["ms_saved"]={k:times[k+"_fp"]-times[k+"_interior"] for k in ("e1","e2")}
        rows["interaction_ms"]=rows["ms_saved"]["e1"]-rows["ms_saved"]["e2"]
    return result


def credit(d):
    rows={}
    history=set()
    probes=set()
    board=set()
    for fn in ("out-credit.json","live-credit.json"):
        data=read(d/fn)
        board.add(data["board"])
        for idx,rec in data["rows"].items():
            assert idx not in rows
            assert rec["bitwise_checked"]==["num","mass","peak","guard","output_before_fallback"]
            history.add(rec["source"])
            probes.add(rec["instrumented"])
            times={k:time_ms(v) for k,v in rec["timing"].items()}
            us={k:round(1000*(v-times["control"]),3) for k,v in times.items()}
            assert us==rec["added_us"] and len(us)==26
            rows[idx]={"context":rec["context"],"added_us":us,"unmodified_ms":times["native"],
                "control_ms":times["control"],"range_us":{k:round(1000*(
                 max(v["samples_ms"])-min(v["samples_ms"])),3) for k,v in rec["timing"].items()}}
    assert len(history)==len(probes)==len(board)==1 and len(rows)==5
    return dict(board=board.pop(),reference=history.pop(),probe=probes.pop(),rows=rows)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--extra",action="append",default=[])
    a=ap.parse_args()
    out=dict(interpolation=interpolation(a.root),cross=cross(a.root),credits={})
    for name in ["credit11"]+a.extra:
        out["credits"][name]=credit(a.root/name)
    for source in ("held11","pairs12"):
        out[source]={tag:pairing(a.root/source/(tag+".json"),False) for tag in ("logbook","tables")}
    out["pairs12"]["clock"]=pairing(a.root/"pairs12/pairing.json")
    a.output.write_bytes((json.dumps(out,allow_nan=False,indent=2)+"\n").encode())


if __name__=="__main__":
    main()
