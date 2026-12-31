"""M232. Review one paired schedule study. No paths or requests in output."""
from argparse import ArgumentParser
import json
from pathlib import Path
from random import Random
from statistics import fmean
from crossover_review import trace,effects,digest,read,FIELDS
from ffn_grid_compare import ARM,allowed,control,recipe,sequence
from issue_receipt import checked_metadata,ledger
from ffn_issue_live import IMAGE as GATE
from ffn_duet_live import IMAGE as DOWN
from ffn_compiler_ab import code_hash


def libraries(plan,lab):
    # The integrated launcher adds the two Decode libraries from the chain
    # proof and the third one from the compact 13/164 proof.
    d=plan["decode_checked"]
    assert all(d[k]==lab[k] for k in ("bus","index"))
    assert set(lab["libraries"])=={"ffn_route","ffn_top8"}
    assert set(d["libraries"])=={"ffn_rank","ffn_tail"}
    hand=d["compact"]
    assert hand["gate"]==13 and hand["mode"]==164
    merged={**lab["libraries"],**d["libraries"],"ffn_product":hand["library"]}
    assert merged==plan["proof"]["libraries"]
    return merged


def proof(job,first,second):
    p=read(job/"ffn-plan.json")
    q=read(job/"requests.json")
    resource=bool(p.get("budget_grid"))
    assert resource==(second is None)
    records=[ledger(folder) for folder in ((job,first) if resource else (job,first,second))]
    assert [r["task"] for r in records]==(["natural","lab"] if resource else ["natural","lab","lab"])
    assert all(r["source"]==p["study"]["source"] for r in records)
    assert records[0]["counts"]==dict.fromkeys(["s296",ARM],16)
    assert records[0]["components"]==records[1]["components"]
    assert p["proof"]["sha256"]==records[1]["evidence"]
    a=read(first/"ffn-lab.json")
    if resource:
        from ffn_budget import prove,allowed as check
        from ffn_recipe import validate_grid
        check(p)
        validate_grid("p_duet",a)
        assert p["proof"]["wave_budget"]==a["wave_budget"]
        prove(a["wave_budget"],a["binaries"]["p_duet"],a["norm"])
        assert not (job/"comparison").exists()
    else:
        c=p["comparison"]
        assert p["proof"].get("wave_budget")==a.get("wave_budget")
        assert c==control(a,read(second/"ffn-lab.json"),records[2]["evidence"])
    assert a["contracts"]==p["overlay"]
    libraries(p,a)
    for name,value in p["proof"]["binaries"].items():
        assert value==a["binaries"][name.removesuffix("+cross")]
    assert all(digest(job/k)==h for k,h in p["overlay"].items())
    assert all(digest(job/(k+".so"))==h for k,h in p["proof"]["libraries"].items())
    for k,obj,filename in (("gate",GATE,"ffn-issue-loaded.json"),("down",DOWN,"ffn-down-loaded.json")):
        if resource:continue
        binary=job/"comparison"/obj
        assert digest(binary)==c[k+"_issue"]["after"]
        assert code_hash(binary.read_bytes())==c[k+"_issue"]["code"]
        loaded=job/"comparison"/filename
        if k in c["changed"]:
            assert checked_metadata(read(loaded))==records[2]["components"][k]
        else:
            assert not loaded.exists()
            assert digest(binary)==digest(job/obj)
    assert q["complete"] and q["natural"] and not q.get("timing_ineligible")
    g=q["ffn_graphs"]
    assert g["capture_slots"]==[0,1] and g["counts"]==dict.fromkeys("rgt",48)
    assert g["product_links"]==48 and g["overrides"]["gate"]["kernel_mode"]==13
    assert g["overrides"]["tail"]["mode"]==164
    seen={}
    for n,r in enumerate(q["samples"]):
        i=n//2
        assert i==r["pair"] and r["arm"]==p["arms"][(i+n)%2]
        audit=r["audit"]
        assert audit["ffn_graph"]==dict(slot=(i+n)%2,mode="rgt",proof=g["id"])
        key=(r["input_hash"],r["output_hash"],r["domain"])
        assert seen.setdefault(i,key)==key
    assert len(seen)==16 and {seen[i][2] for i in range(3)}=={"lookup","squad","hotpot"}
    return p,g["id"]


def validate(p,graph,data):
    resource=bool(p.get("budget_grid"))
    if resource:
        from ffn_budget import allowed as budget_allowed,active,VISITS
    fixed="wave_budget" in p["proof"] and not resource
    if fixed:
        from ffn_budget import VISITS,expected
        spec=p["proof"]["wave_budget"]
        assert spec==expected(spec["policy"])
    masks=budget_allowed(p) if resource else allowed(p)
    assert data["verified"] and data["diagnostic"] and data["policies"]==list(masks)
    assert data["first"]==p["proof"]["sha256"]
    assert data["second"]==(None if resource else p["comparison"]["sha256"])
    assert data["matched"]==36*len(masks) and data["graph_id"]==graph
    images={z:(active if resource else recipe)(p,z)["proof"]["binaries"][ARM] for z in masks}
    timed={z:[[] for i in range(16)] for z in masks}
    for section,calls in (
        ("untimed",[(0,z) for z in masks]),
        ("rows",[(i,z) for i in range(16) for z in sequence(i,masks)]),
        ("traces",[(i,z) for i in range(3) for z in sequence(i,masks)[:len(masks)]])):
        for r,(i,z) in zip(data[section],calls,strict=True):
            if resource:
                assert r["resource"]==dict(**active(p,z)["proof"]["wave_budget"],calls=VISITS)
            elif fixed:
                assert r["resource"]==dict(**spec,calls=VISITS)
            else:assert "resource" not in r
            assert r["prompt"]==i and r["policy"]==z
            assert r["file"]==(f"ffn-grid-{z}-dev{i}.trace.json" if section=="traces" else None)
            assert r["graph"]==dict(slot=1,mode="rgt",proof=graph) and r["replays"]==127
            assert r["encoder"]==images[z]["encode"]["sha256"]
            assert r["calls"]==192 and all(r[k]==images[z][k]["sha256"] for k in ("gate","down"))
            assert all(0<r[k]<60 for k in FIELDS) and r["wall_s"]>=max(r[k] for k in FIELDS[:2])
            if section=="rows": timed[z][i].append(r)
    assert all(len(pair)==2 for rows in timed.values() for pair in rows)
    return timed


def contrasts(masks):
    # Positive = shorter. A positive interaction indicates super-additive savings.
    if len(masks)==2: return {"total":{0:1,masks[1]:-1}}
    assert tuple(masks)==(0,1,2,3)
    return dict(total={0:1,3:-1},gate={0:1,1:-1},down={0:1,2:-1},
                gate_after_down={2:1,3:-1},down_after_gate={1:1,3:-1},
                interaction={0:-1,1:1,2:1,3:-1})


def stats(timed,repeat=10000,*,weights_by_name=None):
    rng=Random(232)
    def draw(n): return [[rng.randrange(n) for _ in range(n)] for _ in range(repeat)]
    draws,balanced=draw(16),draw(8)
    out={}
    for k in FIELDS:
        ms={z:[fmean(v[k] for v in pair)*1000 for pair in rows] for z,rows in timed.items()}
        contrast={}
        for key,weights in (weights_by_name or contrasts(tuple(timed))).items():
            delta=[sum(w*ms[z][i] for z,w in weights.items()) for i in range(16)]
            contrast[key]=effects(delta,draws,balanced)
            contrast[key]["by_square_ms"]=[fmean(delta[i::len(ms)]) for i in range(len(ms))]
        out[k]=dict(means_ms={z:fmean(values) for z,values in ms.items()},effects=contrast)
    return out


def report(job,first,second):
    p,graph=proof(job,first,second)
    data=read(job/"ffn-grid-pairs.json")
    rows=validate(p,graph,data)
    budgets=bool(p.get("budget_grid"))
    if budgets:
        from ffn_budget import expected,POLICIES
        effects_map=dict(joint={0:1,1:-1},post={1:1,2:-1},encode={2:1,3:-1},
                         norms={0:1,2:-1},total={0:1,3:-1})
    else:
        effects_map=contrasts(tuple(rows))
    ret=dict(kind="budgets" if budgets else "schedules",source=p["study"]["source"],
             request_sha=digest(job/"requests.json"),
             diagnostic=True,first=data["first"],second=data["second"],graph=graph,
             crossover_sha=digest(job/"ffn-grid-pairs.json"),policies=list(rows),
             n=16,per_policy=32,seed=232,replicates=10000,stats=stats(rows,weights_by_name=effects_map))
    if budgets:
        ret["images"]=p["proof"]["binaries"][ARM]
        ret["budgets"]={z:expected(POLICIES[z]) for z in rows}
    else:
        if "wave_budget" in p["proof"]:
            ret["fixed_budget"]=p["proof"]["wave_budget"]
        ret["images"]={z:{k:recipe(p,z)["proof"]["binaries"][ARM][k] for k in ("gate","down","encode")} for z in rows}
    traces=trace(job,data,False,records_only=True)
    table={(r["prompt"],r["policy"]):r for r in traces}
    ret["trace"]={"records":traces,"separate_replay":True,"mean_saved_ms":{}}
    for key,weights in effects_map.items():
        ret["trace"]["mean_saved_ms"][key]={
            stage:{part:fmean(sum(w*table[i,z][stage][part] for z,w in weights.items()) for i in range(3))
                for part in traces[0][stage]} for stage in ("prefill","decode","graph")}
    return ret


if __name__=="__main__":
    cli=ArgumentParser()
    for arg in ("job","first","second","out"): cli.add_argument(arg,type=Path,**({"nargs":"?"} if arg=="second" else {}))
    a=cli.parse_args()
    result=report(a.job,a.first,a.second)
    with a.out.open("x") as dst: json.dump(result,dst,allow_nan=False,indent=2)
