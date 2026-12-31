"""Recompute within-graph estimates from de-identified clocks only.

This supplements the original device-side grid_review which inspects each
request, module and launch. It cannot re-observe a loaded module off device.
The first direct natural pair and the subsequent crossover are distinct.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from grid_review import ARM,FIELDS,contrasts,digest,read,sequence,stats
from ffn_budget import POLICIES,VISITS,expected,lab_request
from ffn_duet_live import validate as down_proof
from ffn_issue_live import validate as gate_proof,validate_rounding

HERE=Path(__file__).resolve().parent/"evidence"


def publish(job,target):
    original=job/"ffn-grid-pairs.json"
    raw=read(original)
    assert raw["verified"] and raw["diagnostic"] and raw["matched"]==144
    assert raw["policies"]==[0,1,2,3]
    values=[]
    for i,s in enumerate(raw["rows"]):
        p=i//8
        assert s["policy"]==sequence(p,raw["policies"])[i%8] and p==s["prompt"]
        assert s["graph"]==dict(mode="rgt",slot=1,proof=raw["graph_id"]) and s["replays"]==127
        assert s["calls"]==192
        # Never export row-level input, output, tokens, paths, log or text.
        values.append([float(s[k]) for k in FIELDS])
    assert len(values)==128
    with target.open("x") as f:
        json.dump(dict(crossover_sha=digest(original),seconds=values),f,allow_nan=False)


def comparisons(x,clocks):
    assert clocks["crossover_sha"]==x["crossover_sha"] and x["diagnostic"]
    assert set(clocks)=={"crossover_sha","seconds"} and len(clocks["seconds"])==128
    m=x["policies"]
    assert m==[0,1,2,3] and x["n"]==16 and x["per_policy"]==32
    assert x["kind"] in ("schedules","budgets") and x["seed"]==232 and x["replicates"]==10000
    obj={k:[[] for _ in range(16)] for k in m}
    for n,row in enumerate(clocks["seconds"]):
        i=n//8
        mask=sequence(i,m)[n%8]
        assert len(row)==3 and all(math.isfinite(v) and 0<v<60 for v in row)
        assert row[2]>=max(row[:2])
        obj[mask][i].append(dict(zip(FIELDS,row)))
    blocks=x["kind"]=="budgets"
    weights=(dict(joint={0:1,1:-1},post={1:1,2:-1},encode={2:1,3:-1},
                  norms={0:1,2:-1},total={0:1,3:-1}) if blocks else contrasts(tuple(m)))
    rebuilt=stats(obj,weights_by_name=weights)
    # Different Python minor versions can use different float summation.
    for k,v in rebuilt.items():
        saved=x["stats"][k]
        for z,t in v["means_ms"].items():
            assert math.isclose(saved["means_ms"][str(z)],t,abs_tol=1.e-8)
        assert saved["effects"].keys()==v["effects"].keys()
        for role,new in v["effects"].items():
            old=saved["effects"][role]
            assert old.keys()==new.keys() and old["wins"]==new["wins"]
            for key,a in new.items():
                b=old[key]
                if type(a) is list:
                    assert all(abs(t-u)<1.e-8 for t,u in zip(a,b,strict=True))
                else:assert abs(a-b)<1.e-8
    assert x["trace"]["separate_replay"]
    tab={(s["prompt"],s["policy"]):s for s in x["trace"]["records"]}
    assert len(x["trace"]["records"])==len(tab)==12
    assert all(t["packet_audit"]["checked"]==127 and t["packet_audit"]["nodes_per_graph"]==436
               for t in tab.values())
    for role,contrast in weights.items():
        for stage,v in x["trace"]["mean_saved_ms"][role].items():
            for key,s in v.items():
                actual=fmean(sum(a*tab[i,z][stage][key] for z,a in contrast.items())for i in range(3))
                assert abs(actual-s)<1.e-8
    return rebuilt


def validate_grid(x,clocks,direct,first,second):
    assert direct["commit"]==x["source"]==first["study"]
    assert direct["proof"]==x["first"]==first["sha256"]
    assert direct["source"]==x["request_sha"] and first["bus"]==direct["bus"]
    assert direct["n"]==16 and direct["natural"] and direct["graph_replays"]==127
    assert direct["comparisons"][ARM]["identical_sequences"]==16
    dec=direct["decode_capture"]
    assert dec["id"]==x["graph"] and dec["capture_slots"]==[0,1] and dec["product_links"]==48
    assert dec["counts"]==dict.fromkeys("rgt",48)
    assert dec["overrides"]["gate"]["kernel_mode"]==13 and dec["overrides"]["tail"]["mode"]==164
    assert set(direct["development_projections"])=={"lookup","hotpot","squad"}
    for raw in (first,second):
        if raw is None:continue
        assert first["fixture"]==raw["fixture"] and first["bus"]==raw["bus"]
        assert raw["study"]==x["source"] and raw["reference"]==first["reference"]
        gate_proof(raw["gate_issue"],raw["binaries"])
        down_proof(raw["down_issue"],raw["binaries"])
        validate_rounding(raw)
        assert set(raw["site_checks"])=={"0","60","120","191"}
        for site in raw["site_checks"].values():
            assert site["timed_output_exact"] and site["selection_bits"]==[0]*8
            check=site["checks"]["p_duet"]
            assert check["exact"] and check["ok"] and check["output_l2"]<.01
            assert check["gate_bits"]==65536*768
            assert site["vendor"]["solution"]=="13001+23001"
    budget=lab_request(first)
    for item in direct["development_projections"].values():
        assert item["calls"]==item["selection"]["checked"]==item["verified"]["launches"]==192
        assert item["verified"]["bit_differences"]==0 and item["verified"]["untimed"]
        assert item["binaries"]==first["binaries"]["p_duet"]
        if budget:assert item["wave_budget"]==dict(**budget,calls=VISITS)
    bins=first["binaries"]["p_duet"]
    if x["kind"]=="budgets":
        assert second is None and x["second"] is None
        assert x["images"]==bins and budget==expected(POLICIES[3])
        assert x["budgets"]=={str(i):expected(z) for i,z in enumerate(POLICIES)}
    else:
        assert second and x["second"]==second["sha256"]
        assert budget==lab_request(second)==x.get("fixed_budget")
        new=second["binaries"]["p_duet"]
        assert {k for k in bins if new[k]!=bins[k]}=={"gate","down"}
        for z in x["policies"]:
            assert x["images"][str(z)]==dict(gate=(new if z&1 else bins)["gate"],
                down=(new if z&2 else bins)["down"],encode=bins["encode"])
    table=comparisons(x,clocks)
    return dict(source=x["source"],direct_gate=first["gate_issue"]["schedule"].get("gate_recipe","publish8"),
                direct_down=first["down_issue"]["key"],direct_budget=budget and budget["policy"],
                graph=x["graph"],crossover=table)


def audit(prefix,folder=HERE):
    def get(tag):return read(folder/(prefix+tag+".json"))
    x=get("")
    b=x["kind"]=="budgets"
    return validate_grid(x,get("-clocks"),get("nat"),get("op-op" if b else "base-op"),None if b else get("op-op"))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    modes=p.add_subparsers(dest="mode",required=True)
    device=modes.add_parser("export")
    device.add_argument("job",type=Path)
    device.add_argument("dest",type=Path)
    cpu=modes.add_parser("verify")
    cpu.add_argument("prefix")
    cpu.add_argument("--folder",type=Path,default=HERE)
    opt=p.parse_args()
    if opt.mode=="export":publish(opt.job,opt.dest)
    else:print(json.dumps(audit(opt.prefix,opt.folder),allow_nan=False,indent=2))
