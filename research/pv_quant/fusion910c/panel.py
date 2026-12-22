"""Summarise same-die graph repeats and bound separate PipeUtilization passes.

No trace or cost-probe numbers may be used as production latency.
The two rank inputs here are replayed separately on one die.
"""
import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from timing import interval


REPLAY = "c8-paged-int8-pv-replay-v11"
DATAPOINTS = ("Duration", "aic_mac_time", "aic_scalar_time", "aic_fixpipe_time",
              "aic_mte2_time", "aic_mte1_time", "aiv_time", "aiv_vec_time",
              "aiv_scalar_time", "aiv_mte2_time", "aiv_mte3_time")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def verify_counters(root,entry):
    file=root/"profiles"/entry["csv"]
    assert digest(file)==entry["sha256"]
    with file.open(newline="",encoding="utf-8-sig") as fh:
        rows=[r for r in csv.DictReader(fh) if r["Name"]=="token_prefill_carried"]
    spec=entry["kernels"]["token_prefill_carried"]
    assert len(rows)==spec["count"]>=3
    out={}
    for name in DATAPOINTS:
        k=name+"(us)"
        value=median(float(r[k]) for r in rows)
        assert abs(value-spec["median_counters"][k])<.005
        out[name]=value
    return dict(median_us=out,n=len(rows),source=digest(file))


def paired(series,candidate):
    assert len(series)==len(candidate) and all(x>0 for x in series+candidate)
    delta=[1000*(x-y) for x,y in zip(series,candidate)]
    return dict(saved_us=median(delta),ci95_us=interval(delta),n_faster=sum(y>0 for y in delta))


def report(folder,tag,diagnostics):
    root=Path((folder/(tag+".path")).read_text().strip())/REPLAY
    path=root/"report.json"
    data=json.loads(path.read_bytes())
    cfg=data["config"]
    assert data["completed"] and cfg["private"] and not cfg.get("diagnose")
    assert cfg["standalone_context"] in (16384,24576,32768)
    probes=any("no-" in x["name"] for x in cfg.get("variants",{}).values())
    assert bool(cfg.get("cost_probes"))==probes
    if diagnostics:
        assert probes
    else:
        assert not probes
    result=dict(tag=tag,board=cfg["board"],context=cfg["standalone_context"],
                repeats=cfg["rounds"],sha256=digest(path),diagnostic_only=probes,ranks={})
    assert {str(i) for i in cfg["ranks"]}==set(data["ranks"])
    for rank,r in data["ranks"].items():
        rows={}
        result["ranks"][rank]=dict(input_sha256=r["sha256"],arms=rows)
        for key,series in r["times"].items():
            assert len(series)==cfg["rounds"] and min(series)>0
            name=cfg.get("variants",{}).get(key,{}).get("name",key)
            assert name not in rows
            item=rows[name]=dict(full_ms=median(series),vs_page_b=paired(r["times"]["pv8"],series))
            if r.get("ready"):
                item["ready_ms"]=median(r["ready"][key])
            if "cann" in r["times"]:
                item["vs_vendor"]=median(r["times"]["cann"])/item["full_ms"]
            if key=="cann":
                continue
            obj = (root.parent/"c8-shared-main-k-build-v2"/("shared-"+key+".o")
                   if key in ("s8","f16") else root/"input"/(key+".o"))
            assert digest(obj)==data["sha256"][key]
            obs=r["stats"][key]
            assert abs(item["full_ms"]-obs["ms"])<.000001
            item["binary"]=data["sha256"][key]
            if not probes:
                assert obs["repeat"]
                item["same_as_b"]=obs.get("same_as_b")
                item["drift"]=obs["l2"]
                item["checks"]={}
                for case in ("normal","stress","boundary"):
                    if key in r.get(case,{}):
                        chk=r[case][key]
                        item["checks"][case]=dict(rejected=chk["rejects"],flag_diff=chk["flag_diff"],
                            fallback_exact=chk["rejection_exact"],l2=chk["error"]["l2"],
                            reference=chk["reference"])
                        if "bits" in chk:
                            ctl=r[case]["var0"]
                            assert len(chk["bits"])==len(chk["mask_bits"])==64
                            item["checks"][case].update(
                                output_bits=chk["bits"],mask_bits=chk["mask_bits"],
                                same_bits_as_first=(chk["bits"],chk["mask_bits"])==
                                    (ctl["bits"],ctl["mask_bits"]))
            if "direct" in r.get("profiles",{}).get(key,{}):
                item["direct_aiv_aic"]=verify_counters(root,r["profiles"][key]["direct"])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dir",type=Path,required=True)
    parser.add_argument("--diagnostics",action="store_true")
    parser.add_argument("--save",type=Path,required=True)
    parser.add_argument("runs",nargs="+")
    args=parser.parse_args()
    output=[report(args.dir,s,args.diagnostics) for s in args.runs]
    print("audit",[(x["tag"],x["board"],x["context"],len(x["ranks"])) for x in output])
    args.save.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
