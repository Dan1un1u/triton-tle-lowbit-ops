"""M197/M215. Measure a Gate or Down change on one slot of the S296 pair.

Keep both the prefill selection algorithm and the complete Decode graph fixed.
After the S296 trial, use M183 for the Gate study and M197 for Down.
"""
from pathlib import Path

from ffn_mode import order

ARMS=("p_top8+cross","p_issue+cross")
DUET=("p_issue+cross","p_duet+cross")


def collect(engine,report,args,plan,rpc,validate,bind):
    import pv_common as common
    import system_study
    assert report["complete"] and report["natural"] and plan["audit_dev"] and not plan.get("panel")
    duet="down_issue" in plan
    arms=DUET if duet else ARMS
    budget=bool(plan.get("budget_grid"))
    grid="comparison" in plan or budget
    resource="wave_budget" in plan["proof"]
    if resource:from ffn_budget import require
    assert plan["arms"]==["s296",arms[1]] and plan["packed_decode"]==164
    assert not (plan.get("device_crossover") or plan.get("value_audit"))
    g=report["ffn_graphs"]
    assert g["product_links"]==48 and g["capture_slots"]==[0,1]
    assert g["overrides"]["gate"]["kernel_mode"]==13 and g["overrides"]["tail"]["mode"]==164
    assert g["counts"]==dict.fromkeys("rgt",48)
    proof=plan["proof"]
    lhs,rhs=[proof["binaries"][k] for k in arms]
    different={"down" if duet else "gate"}
    if grid and "encoding" in plan:
        from ffn_encoder_live import valid
        valid(lhs["encode"],rhs["encode"])
        different.add("encode")
    assert lhs.keys()==rhs.keys() and {k for k in lhs if lhs[k]!=rhs[k]}==different
    cases,_=common.read_inputs(args.shards,args.limit)
    observed={(x["pair"],x["arm"]):x for x in report["samples"]}
    assert len(cases)==16 and len(observed)==32
    params=common.sampler(True)
    out=dict(diagnostic=True,verified=False,arms=arms,rows=[],traces=[],matched=0,
             graph_id=g["id"],issue=plan["gate_issue"],gates=[a["gate"] for a in (lhs,rhs)])
    if duet:
        out.update(down_issue=plan["down_issue"],downs=[a["down"] for a in (lhs,rhs)])
    if grid:
        from ffn_grid_compare import sequence
        if budget:
            from ffn_budget import allowed,active as recipe,POLICIES
            second=None
        else:
            from ffn_grid_compare import allowed,recipe
            second=plan["comparison"]["sha256"]
        policies=allowed(plan)
        assert duet
        out=dict(diagnostic=True,verified=False,policies=policies,rows=[],traces=[],matched=0,
                 first=proof["sha256"],second=second,graph_id=g["id"])
    selected=rpc(engine,"graph",1)
    assert selected==dict(mode="rgt",slot=1,proof=g["id"])

    def run(i,z,filename=None,verify=False):
        arm=arms[1] if grid else arms[z]
        active=recipe(plan,z) if grid else plan
        if budget:
            assert rpc(engine,"set_budget",z)==POLICIES[z]
        elif grid:
            assert rpc(engine,"schedule",z)==[bool(z&1),bool(z&2),bool(z&4)]
        assert common.rpc(engine,"select_mix_norm","rowparity")=="rowparity"
        assert rpc(engine,"verify" if verify else "select",arm)
        if filename:
            assert common.rpc(engine,"start_native_profile","/work/"+filename)==0
        try:
            row,_=common.natural_request(engine,params,cases[i][2][1])
        finally:
            if filename:
                assert engine.collective_rpc("stop_native_profile",timeout=360)==[0]
        actual=rpc(engine,"finish")
        if resource:require(active["proof"],actual)
        assert actual["arm"]==arm and actual["calls"]==192
        assert actual["binaries"]==active["proof"]["binaries"][arm]
        assert actual["route_sha256"]==proof["libraries"]["ffn_route"]
        assert actual["selection"]==dict(variant=8,calls=192,checked=192 if verify else 0,
                                           sha256=proof["libraries"]["ffn_top8"])
        if verify:
            assert actual["verified"]["untimed"] and actual["verified"]["launches"]==192
            assert actual["verified"]["bit_differences"]==0
            from ffn_encoder_live import require_audit
            require_audit(actual,proof["binaries"]["s296"])
        for name in ("input_hash","output_hash"):
            assert row[name]==observed[i,arms[1]][name]==observed[i,"s296"][name]
        a=row["audit"]
        assert a["ffn_graph"]==selected and a["mix_norm"]["mode"]=="rowparity"
        validate(row)
        bind(arm,report,active,a)
        system_study.hit_proof(a,report["dataflow"],report["expert_proof"])
        system_study.mix_stamp(report,a)
        out["matched"]+=1
        return dict(prompt=i,policy=z,graph=a["ffn_graph"],replays=a["graph_replays"],file=filename,
                    encoder=actual["binaries"]["encode"]["sha256"],gate=actual["binaries"]["gate"]["sha256"],calls=actual["calls"],
                    down=actual["binaries"]["down"]["sha256"],
                    **(dict(resource=actual["wave_budget"]) if resource else {}),
                    **{k:row[k] for k in ("prefill_s","decode_s","wall_s")})

    if grid:
        path=Path("ffn-grid-pairs.json")
        out["untimed"]=[run(0,z,verify=True) for z in policies]
        for i in range(16):
            for z in sequence(i,policies):
                out["rows"].append(run(i,z))
            common.publish(path,out)
            print("same-graph schedule",i,out["matched"],flush=True)
        assert {c[2][0] for c in cases[:3]}=={"squad","lookup","hotpot"}
        for i in range(3):
            for z in sequence(i,policies)[:len(policies)]:
                out["traces"].append(run(i,z,f"ffn-grid-{z}-dev{i}.trace.json"))
        assert out["matched"]==36*len(policies)
        if budget:
            assert rpc(engine,"set_budget",3)==POLICIES[-1]
        else:
            assert rpc(engine,"schedule",0)==[False,False,False]
        out["verified"]=True
        common.publish(path,out)
        return
    dest=Path("ffn-issue-pairs.json")
    # Warm both controls and verify all 192 layer/chunk sites before timing.
    out["untimed"]=[run(0,z,verify=True) for z in (0,1)]
    for i in range(16):
        for z in order(i):
            out["rows"].append(run(i,z))
        common.publish(dest,out)
        print(arms[1],i,out["matched"],flush=True)
    assert {c[2][0] for c in cases[:3]}=={"squad","lookup","hotpot"}
    for i in range(3):
        for z in (i%2,1-i%2):
            out["traces"].append(run(i,z,f"ffn-issue-{z}-dev{i}.trace.json"))
    assert out["matched"]==72
    out["verified"]=True
    common.publish(dest,out)
