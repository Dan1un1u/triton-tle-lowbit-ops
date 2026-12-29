"""Group by case and layer. Scalar L2 values are fractions, not percentages."""
import argparse
import math
from pathlib import Path
import json
from statistics import median


def read(p):
    return json.loads(p.read_bytes())


def stats(numbers):
    x = list(numbers)
    assert x and all(math.isfinite(q) for q in x)
    return dict(n=len(x),minimum=min(x),median=median(x),maximum=max(x))


def summarize_rows(rows):
    rows = list(rows)
    assert all(r.keys() == rows[0].keys() for r in rows)
    return {k:stats(r[k] for r in rows) for k in rows[0]}


def aggregate_route(data):
    resp = read(data)["data"]
    assert len(resp)==5 and all(r["rows"]==240 for r in resp)
    totals = {key:sum(r[key] for r in resp) for key in ("rows","changed","tie_either","changed_tied",
                "changed_non_tied","changed_equal_logits","changed_tight","both_low","both_high")}
    totals["residual"] = {k:sum(r["residual"][k] for r in resp) for k in (
        "values","rne_vs_native","away_vs_native","rne_vs_custom")}
    totals["top8_against_native"] = {k:sum(r["post"][k]["rne"]["native_low"] for r in resp)
        for k in resp[0]["post"]}
    for arm in ("native","custom"):
        totals[arm+"_top8_mismatch"] = sum(r[arm]["low_index"] for r in resp)
    for name in ("set_changed","same_set"):
        values = [r[name] for r in resp if r[name]["layer_out"] is not None]
        if values:
            totals[name]=summarize_rows(values)
    return totals


def cascade(path):
    vals = read(path)["records"]
    out = {}
    for tag in (3,4,"both"):
        rows = [s for s in vals if s["chunk"]==tag or tag=="both"]
        stats = {k:sum(z[k] for z in rows) for k in ("rows","context_changed","projection_changed",
            "predicted","predicted_tight","predicted_tied","observed","observed_tight","matched_observed")}
        for key in ("checks","top8_disagree","low_index_disagree"):
            stats["validation_"+key] = sum(r[key] for z in rows for r in z["validation"])
        def mass(group,key,j):
            return sum(z["energy"][group][key][j] for z in rows if group in z["energy"])
        for k in ("context","output_proj","residual","mlp_out","after_skip"):
            a,b = [mass(t,k,0) for t in ("changed","same")]
            c,d = [mass(t,k,1) for t in ("changed","same")]
            stats[k] = dict(changed_relative=math.sqrt(a/c) if c else None,
                            stable_relative=math.sqrt(b/d) if d else None,
                            changed_energy_share=a/(a+b) if a+b else None)
        out[str(tag)]=stats
    return out


def local(out,root):
    group = {}
    for k in ("full","cascade"):
        group[k] = {(v["case"],v["layer"]):v for v in map(read,(root/k).glob("*.json"))}
    assert group["full"].keys()==group["cascade"].keys() and len(group["full"])==20
    out["parity"]=read(root/"parity.json")
    for arm in "EF":
        assert out["parity"][arm]==dict(arm=arm,pairs=80,equal_values=dict(
            context=80*8192*32*128,output_proj=80*8192*2048))
    ulps=[]
    for k,x in group["full"].items():
        y=group["cascade"][k]
        assert not x["cascade"] and y["cascade"]
        assert x["identical_qkv_and_center"] and y["identical_qkv_and_center"]
        assert x["guard"]==y["guard"] and x["guard_xor"]==y["guard_xor"]
        for i in ("1","2","3","4"):
            for tag in ("context","output_proj"):
                # Raw paired tensors are exact (capture_parity.py). Different CPU
                # thread counts can sum squared values in a different order.
                a,b=(obj["device"]["chunks"][i][tag] for obj in (x,y))
                ulps.append(abs(a-b)/max(math.ulp(a),math.ulp(b)))
        assert x["device"]["whole"]["mlp_out"]==0
    out["l2_report_ulp"]=stats(ulps)
    assert max(ulps)<=4
    real=list(group["full"].values())
    for arm in "EF":
        records=[x["full_oracle"][arm] for x in real]
        assert all(r["checked_values"]==33554432 and r["l2"]<.01 for r in records)
        out[arm+"_oracle"]=summarize_rows(records)
    out["guard_xor"] = sum(v["guard_xor"] for v in real)
    out["cache"]={}
    for k in ("q","k","v"):
        a = [v["cache"][k] for v in real]
        out["cache"][k] = dict(l2=stats(s["algorithm_l2"] for s in a),
                              max_scale_rel=max(s["max_scale_rel"] for s in a),
                              values=sum(s["values"] for s in a),
                              nearest_mismatch=sum(s["other_nearest"] for s in a),
                              largest_code_difference=max(s["max_code_delta"] for s in a))
    z = [v["softmax"] for v in real]
    out["softmax"] = {name:sum(s[name] for s in z) for name in (
        "rows","unrepaired","near_saturation","below_table","above_limit")}
    out["softmax"]["l2"] = summarize_rows(q["l2"] for q in z)
    for name in ("bounded_mass","missed_mass"):
        out["softmax"][name]=stats(q[name] for q in z)
    out["live_cascade"] = {}
    for key in ("3","4","whole"):
        rows = [v["device"] for v in group["cascade"].values()]
        out["live_cascade"][key] = summarize_rows(r["whole"] if key=="whole" else r["chunks"][key]
                                                   for r in rows)


def aggregate(root):
    obj = {}
    local(obj,root)
    proj = [read(p)["values"] for p in (root/"proj").glob("*.json")]
    exp = [read(p) for p in (root/"expert").glob("*.json")]
    assert len(proj)==len(exp)==5
    obj["projections"] = {k:summarize_rows(z[k] for z in proj) for k in ("q","k","v","o")}
    obj["projections"]["norm"] = summarize_rows({k:m for k,m in z.items() if len(k)>1} for z in proj)
    obj["experts"] = dict(tokens=sum(x["tokens"] for x in exp),
                          routes=sum(x["routes"] for x in exp), route_changes=sum(x["routes_changed"] for x in exp),
                          l2=summarize_rows({k:r["l2"] for k,r in z["steps"].items()} for z in exp))
    obj["routing"] = aggregate_route(root/"routeF.json")
    obj["cascade"] = cascade(root/"propagation.json")
    if (root/"members.json").exists():
        obj["membership"]=read(root/"members.json")["totals"]
    if (root/"routeU.json").exists():
        obj["aligned"] = aggregate_route(root/"routeU.json")
        rows = read(root/"norm.json")["rows"]
        assert len(rows)==36 and all(v["elements"]==8192*2048 for v in rows)
        obj["norm"] = summarize_rows({k:z for k,z in v.items() if k.endswith("_l2")} for v in rows)
    return obj


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    base=p.parse_args().folder
    results=aggregate(base)
    (base/"summary.json").write_bytes((json.dumps(results,indent=2,allow_nan=False)+"\n").encode())
    print(results["cascade"]["both"])
