"""Recompute diagnostic tables. Only board digests and numerical summaries leave the lab."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import sqrt, isclose
from pathlib import Path
from statistics import mean, median

from evidence import read, ident, FROZEN
from joint_caps import run as compute_joint


def sums(rows):
    series=[x[0]/x[1] for x in rows]
    return dict(n=len(rows),l2=sqrt(sum(x[0] for x in rows)/sum(x[1] for x in rows)),
                worst=sqrt(max(series)),violations=sum(v>=.0001 for v in series))


def compare_arms(path):
    data=read(path)
    out=dict(board=ident(data["uuid"]),sha=data["binary_sha256"],ms={})
    assert data["diagnostic"] and data["binary_sha256"]["frozen"]==FROZEN
    for layer in ("144","191"):
        m=data[layer]
        assert set(m)==set(data["binary_sha256"])
        out["ms"][layer]={}
        for k,row in m.items():
            assert not any(row["unwritten"].values())
            if k!="frozen":
                assert row["against_first"] and all(row["against_first"].values())
            assert len(row["samples_ms"])==9 and row["ms"]==median(row["samples_ms"])
            out["ms"][layer][k]=[row["ms"],row["samples_ms"]]
    out["all_alternatives_equal_before_repair"]=["output","peak","mass","guard"]
    return out


def numeric(root):
    axes=read(root/"ax2/axis.json")
    perms=read(root/"ax2/permute.json")
    assert {int(k) for k in axes}=={int(k) for k in perms}==set(range(48))
    summary={}
    for name,table,banks in (("axes",axes,12),("permutations",perms,6)):
        entry={}
        for tag in table["0"]:
            scores=[r[tag] for r in table.values()]
            stats=sums(scores)
            if name=="permutations":
                stats["mass"]=sum(r[2] for r in scores)/sum(r[3] for r in scores)
            entry[tag]=stats
        summary[name]=dict(banks_per_group=banks,rows=48*banks*64*4,variants=entry)
    rounded=read(root/"ax2/rounded.json")
    summary["rounding"]=dict(sha=rounded["binary"],
          data={k:{j:t for j,t in v.items() if j!="mean_increment"} for k,v in rounded["variants"].items()})
    return summary


def limits(root):
    source=root/"limits/observed-panels.json"
    table=read(source)["rows"]
    result=compute_joint(source)[1]
    result["measured"]={}
    for start in (96,144):
        rows=[table[str(j)] for j in range(start,start+48)]
        result["measured"][str(8192*(1+start//48))]={key:sums([r[key]["pivot"] for r in rows])
                                                      for key in rows[0] if key!="timing"}
    result["graph_ms"]={n:{k:v["ms"] for k,v in row["timing"].items()}
                        for n,row in table.items() if "timing" in row}
    return result


def probes(root):
    raw=read(root/"bpack/packing.json")
    packed=dict(sha=raw["sha"],layers={})
    for tag,x in raw["layers"].items():
        assert not any(x["changed"].values())
        packed["layers"][tag]=dict(**{k:v for k,v in x.items() if k!="ms"},
                                   ms={j:s["ms"] for j,s in x["ms"].items()})
    schedule=read(root/"order4/schedules.json")
    reorder=dict(binary=schedule["binary"],runs={})
    for i,row in schedule["items"].items():
        assert set(row["checked"])==set(row["timing"]) and len(row["checked"])==15
        reorder["runs"][i]={k:v["ms"] for k,v in row["timing"].items()}
    inputs=read(root/"pg1/guard-gain.json")
    guards={i:dict(reference=row["reference"],flags=row["flags"],
                   ms={k:v["ms"] for k,v in row["ms"].items()}) for i,row in inputs.items()}
    masks=read(root/"banktest/observed-panels.json")
    assert len(masks["rows"])==48
    mask=dict(binary=masks["binary"],timings={},layers={})
    for i,row in masks["rows"].items():
        if "timing" in row:
            mask["timings"][i]={k:v["ms"] for k,v in row["timing"].items()}
        mask["layers"][i]={k:v["tiles"] for k,v in row.items() if k!="timing"}
    return dict(packed_v=packed,schedule=reorder,guards=guards,head_order=mask)


def cost(root):
    out={}
    for tag in ("scope2","scopeF"):
        scope=read(root/tag/"profile-phases.json")
        host=read(root/tag/"host-scopes.json")
        phases={}
        for p in ("P1","P2","P3","P4"):
            frame=scope["phases"][p]
            phases[p]=dict(wall=frame["marked_ms"],busy=frame["busy_ms"],
                           operations=[x for x in frame["kernels"] if x["kernel"] in (
                              "p800_history_640_depth3","p800_critical_early_kv","order_peaks_vector",
                              "_prefix_codes","_prefix_partials","read_kv_pages","cohort_calibrate_pipeline2")])
        out[tag]=dict(phases=phases,host=host)
    return out


def study(root):
    out=dict(precision=numeric(root),panels=limits(root),dataflow=probes(root),timelines=cost(root),
             probes={tag:compare_arms(root/tag/"test/history.json") for tag in ["pulse2","dual1"]},
             assembly=read(root/"order2/asm-summary.json"),fixed={})
    for name in ("basefp","baseint","sep1","pg1","order2","order4","ofp","l0","l3","qfive"):
        trial=read(root/name/"proof.json")
        t=trial["formal"]
        assert t["board"]==trial["board"] and t["k640"]==trial["binary"]
        out["fixed"][name]=dict(**{k:t[k] for k in ("board","source","request","k640","early_sha","n","medians","seconds","repairs_median")},
            tail={k:dict(impl=r["pytorch"]["l2"],pv=r["pytorch"].get("algorithm_l2"),
                repairs=r["candidate_fallback_tiles"],core=r["timing"]["candidate_main"]["ms"]) for k,r in trial["tail"].items()})
    a,b=out["fixed"]["l0"],out["fixed"]["l3"]
    assert all(a[k]==b[k] for k in ("request","k640","early_sha","board"))
    out["calibration_stack"]=stack(root/"order2/stack.json")
    return out


def stack(file):
    source=read(file)
    result={k:v for k,v in source.items() if k not in ("rows","workers")}
    result.update(raw_sha=sha256(file.read_bytes()).hexdigest(),layers={})
    assert set(map(int,source["rows"]))==set(range(source["first"],source["last"]))
    for index,item in source["rows"].items():
        assert item["checked_values"]==33554432 and item["l2"]<.01 and item["max_head_l2"]<.01
        keys=("source","l2","max_head_l2","algorithm_l2","total","scheduled","surviving","repairs")
        result["layers"][index]={k:item[k] for k in keys if k in item}
        if "algorithm_head_l2" in item:
            result["layers"][index]["worst_pv_head"]=max(item["algorithm_head_l2"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("runs",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_bytes((json.dumps(study(args.runs),indent=2,allow_nan=False)+"\n").encode())
