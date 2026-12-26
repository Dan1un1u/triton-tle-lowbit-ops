"""Test the vector/matrix interaction under the actual fixed P800 policy."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from statistics import median
from math import sqrt, isfinite
import json

ARMS=("ew32_fp","ew32_pv","ew16_fp","ew16_pv")


def parse_define(path):
    return {s.split()[1]:s.split()[2] for s in path.read_text().splitlines()
            if s.startswith("#define PV_")}


def aggregate(root,source):
    data=json.loads(source.read_bytes())
    assert set(data["binaries"])=={"ew32","ew16"} and len(set(data["binaries"].values()))==2
    assert set(data["rows"])==set(map(str,range(96,192)))
    headers={}
    checks={}
    for mode,sha in data["binaries"].items():
        folder=root/(mode+"mix")
        header=headers[mode]=parse_define(folder/"p800_pv_config.hpp")
        assert header["PV_POLICY"]=="29" and header["PV_MERGE"]=="1"
        assert header["PV_TYPE"]==("2" if mode=="ew32" else "1")
        check=json.loads((folder/"checked.json").read_bytes())
        assert check["binary"]==sha and check["board"]==data["board"]
        assert set(check["tail"])=={"144","191"}
        for q in check["tail"].values():
            assert q["verified_full_writes"] and q["independently_checked_guard"]
            assert q["pytorch"]["l2"]<.01 and q["pytorch"]["checked_values"]==33554432
        checks[mode]=check
    delta={k:[v,headers["ew16"][k]] for k,v in headers["ew32"].items() if headers["ew16"][k]!=v}
    assert set(headers["ew32"])==set(headers["ew16"])
    assert set(delta)=={"PV_SHORT","PV_TYPE"}  # PV_SHORT is K384 only
    report=dict(binaries=data["binaries"],board=data["board"],switches=delta,tail=checks,
                source=sha256(source.read_bytes()).hexdigest(),by_context={})
    for offset,context in [(96,24576),(144,32768)]:
        rows=[data["rows"][str(i)] for i in range(offset,offset+48)]
        for i,item in enumerate(rows):
            assert item["repeat_exact"] and item["same_input"] and len(item["controls"])==4
            assert set(item["accuracy"])==set(ARMS)
            for clock in item["timing"].values():
                values=clock["samples_ms"]
                assert len(values)==9 and all(t>0 and isfinite(t) for t in values)
                assert clock["ms"]==median(values)
            if not any((k>>(12*(context==32768)))&63 for k in item["controls"]):
                assert all(t["vs_same_ew_fp"][0]==0 for t in item["accuracy"].values())
        accuracy={}
        timing={}
        for arm in ARMS:
            samples=[r["accuracy"][arm] for r in rows]
            acc=accuracy[arm]=dict(repairs=sum(row["repaired"] for row in samples))
            for key in samples[0]:
                if key=="repaired":
                    continue
                pairs=[r[key] for r in samples]
                assert all(0<=e and m>0 and isfinite(e+m) for e,m in pairs)
                err=[sqrt(e/m) for e,m in pairs]
                acc[key]=dict(peak=max(err),over1=sum(e>=.01 for e in err),
                              pooled=sqrt(sum(e for e,m in pairs)/sum(m for e,m in pairs)))
        for scope in ("core","repaired"):
            totals={k:sum(r["timing"][f"{k}_{scope}"]["ms"] for r in rows) for k in ARMS}
            saved={m:totals[m+"_fp"]-totals[m+"_pv"] for m in ("ew32","ew16")}
            timing[scope]=dict(sum_ms=totals,pv_saved_ms=saved,
                interaction_ms=saved["ew16"]-saved["ew32"])
            print(context,scope,{k:round(v,4) for k,v in totals.items()},saved)
        report["by_context"][context]=dict(accuracy=accuracy,timing=timing,layer=rows)
    return report


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    result=aggregate(args.root,args.root/"ew16mix/joint.json")
    args.out.write_bytes((json.dumps(result,allow_nan=False,separators=(",",":"))+"\n").encode())
