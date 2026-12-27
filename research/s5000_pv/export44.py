"""Export editable R44 comparison tables. Invoke after review44.py --resample.

Rows from repeat experiments use the same question set. Never sum their counts.
UTF-8 with a signature so Excel opens Chinese names in the correct encoding.
"""
import argparse
import csv
from io import StringIO
from pathlib import Path

from report44 import ARM,SCORE,TIME,load

FORMAL=("stage44","cross44","extra44","solo77","same78","origin70","adj44","model51","hold64")
SETS={"stage":"主批 384","extended44":"补充 832"}
PHASES=("Prefill","Decode","整请求")


def triple(measure,i=None):
    return [round(measure[k] if i is None else measure[k][i],7) for k in ("mean","lo","hi")]


def titles(label):
    return [label,label+" 95%下界",label+" 95%上界"]


def formal():
    lead=["题集","同组卡号","证据文件","基准","候选"]
    speed=[[*lead,"请求数","阶段",*titles("基准 ms"),*titles("候选 ms"),
            *titles("净省 ms"),*titles("加速比"),"候选更快对数"]]
    quality=[[*lead,"题数","任务与指标",*titles("基准 %"),*titles("候选 %"),
              *titles("候选减基准 百分点")]]
    for key in FORMAL:
        source=key+"-summary"
        d=load(source)
        board,={v["gpu"] for v in d["metadata"].values()}
        for pair,rel in d["comparisons"].items():
            test,base=pair.split(" vs ")
            b,t=(d["arms"][arm] for arm in (base,test))
            label=[SETS[d["section"]],board,source+".json",ARM[base],ARM[test]]
            for i,k in enumerate(TIME):
                assert abs(b["ms"][k]["mean"]-t["ms"][k]["mean"]-rel["saved_ms"]["mean"][i])<1e-6
                assert abs(b["ms"][k]["mean"]/t["ms"][k]["mean"]-rel["speedup"]["mean"][i])<1e-6
                speed.append([*label,d["n"],PHASES[i],*triple(b["ms"][k]),*triple(t["ms"][k]),
                              *triple(rel["saved_ms"],i),*triple(rel["speedup"],i),rel["wins"][i]])
            for measure,name in SCORE.items():
                n=d["groups"].get(measure.split("_")[0],d["n"])
                quality.append([*label,n,name,*triple(b["quality"][measure]),*triple(t["quality"][measure]),
                                *triple(rel["quality_delta_pp"][measure])])
    return speed,quality


def other_scores(quality):
    # These have no comparable timing measurements.
    for source in ("fresh57","single83"):
        data=load(source)
        d=data["stats"]["fresh"]
        for pair,rel in d["delta_pp"].items():
            test,base=pair.split(" vs ")
            if source=="single83" and "budget" not in (test,base):
                continue  # the same two controls already appear in fresh57
            for k,name in (("exact","检索全对"),("field","字段命中")):
                quality.append(["检索新题 768",data["proof"]["hardware_card"],source+".json",
                                ARM[base],ARM[test],d["n"],name,*triple(d["arms"][base][k]),
                                *triple(d["arms"][test][k]),*triple(rel[k])])
    for domain in ("hotpot","squad","lookup"):
        d=load("domains72")[domain]
        for i,name in enumerate(v for k,v in SCORE.items() if k.startswith(domain+"_")):
            quality.append(["分任务去重","各批同卡","domains72.json",ARM["frozen"],ARM["candidate"],
                            d["n"],name,*triple(d["arms"]["frozen"],i),*triple(d["arms"]["candidate"],i),
                            *triple(d["changes"]["candidate vs frozen"]["delta_pp"],i)])


def operator():
    # Only the output digest permits carrying an independent CPU result onto
    # a time measurement. Timing belongs to the device in layers68.
    raw=load("layers68")
    stat=load("layerstat68")
    assert raw["board"]==stat["gpu"] and stat["matches_production"]
    refs={(c["layer"],c["context"]):c for c in load("alltest44")["cases"]}
    rows=[["单测卡号","层号（从0起）","新增查询","总KV","历史段PV","厂商FP16收页连续 ms",
           "厂商FP16分页 ms","匹配调度FP16 ms","R44 ms","R44活跃层重算标定 ms",
           "R44对更快厂商FP16 ×","R44同合同PyTorch相对L2 %","R44相对匹配FP16的L2 %"]]
    for c in sorted(raw["cases"],key=lambda x:(x["context"],x["layer"])):
        ref=refs.pop((c["layer"],c["context"]))
        key="r44" if c["fp8"] else "matched"
        assert c["digests"][key]==ref["output_sha256"]==ref["reference"]["output_sha256"]
        ms=c["median_ms"]
        vendor=[ms[k] for k in ("fp16_gather","fp16_paged")]
        rows.append([raw["board"],c["layer"],8192,c["context"],"E4M3" if c["fp8"] else "FP16",
                     *[round(x,7) for x in (*vendor,ms["matched"],ms[key],ms.get("r44_cold",ms[key]),
                                             min(vendor)/ms[key],100*ref["reference"]["pytorch_l2"],
                                             100*c["vs_matched_l2"][key])]])
    assert not refs and len(rows)==193
    for ctx,d in stat["by_context"].items():
        parts=[r for r in rows[1:] if r[3]==int(ctx)]
        assert len(parts)==48
        for j,k in enumerate(("fp16_gather","fp16_paged","matched","r44","r44_cold"),5):
            assert abs(sum(r[j] for r in parts)-d["sum_ms"][k])<.00001
    return rows


def export(folder,check=False):
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    speed,quality=formal()
    other_scores(quality)
    for r in quality[1:]:
        assert abs(r[10]-r[7]-r[13])<.00001
    if not check:
        folder.mkdir(exist_ok=False)
    for name,rows in (("latency",speed),("quality",quality),("attention",operator())):
        assert all(len(r)==len(rows[0]) for r in rows)
        dest=folder/(name+".csv")
        tmp=StringIO(newline="")
        csv.writer(tmp).writerows(rows)
        payload=tmp.getvalue().encode("utf-8-sig")
        if check:
            assert payload==dest.read_bytes()
        else:
            dest.write_bytes(payload)
        print(dest.name,len(rows)-1,"rows")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path,help="New directory, or existing for --check")
    p.add_argument("--check",action="store_true")
    a=p.parse_args()
    export(a.folder,a.check)
