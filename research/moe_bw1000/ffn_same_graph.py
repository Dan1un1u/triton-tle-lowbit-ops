"""M196. Diagnostic only. Keep the same executable graph and all buffers.

The policy word and stamp reads are outside request timing. A stamped pair
runs first. Timed requests leave stamps disabled. A second pair follows.
No conditioned kernel qualifies for promotion.
"""
from pathlib import Path

from ffn_mode import order

ARM="p_top8+cross"


def collect(engine,report,args,plan,rpc,validate,bind):
    import pv_common as common
    import system_study

    assert report["complete"] and report["timing_ineligible"] and report["natural"]
    assert plan["audit_dev"] and not plan.get("panel") and plan["arms"]==["s296",ARM]
    g=report["ffn_graphs"]
    assert g["capture_slots"]==[0,1] and g["diagnostic"] and g["product_links"]==48
    assert g["counts"]==dict.fromkeys("rgt",48)
    libs=plan["device_crossover"]["libraries"]
    assert g["overrides"]["gate"]==dict(symbol="controlled_gate",modes=[10,13],library=libs["ffn_modegate"])
    assert g["overrides"]["tail"]==dict(symbol="controlled_tail",modes=[64,164],tree=2,library=libs["ffn_modetail"])
    cases,_=common.read_inputs(args.shards,args.limit)
    observed={(x["pair"],x["arm"]):x for x in report["samples"]}
    assert len(cases)==16 and len(observed)==32
    params=common.sampler(True)
    out=dict(diagnostic=True,verified=False,mode=["10/64","13/164"],stamps=[],rows=[],
             traces=[],matched=0,graph_id=g["id"],libraries=libs)
    selected=rpc(engine,"graph",1)
    assert selected==dict(mode="rgt",slot=1,proof=g["id"])

    clocks=plan.get("event_audit",False)
    if clocks: out.update(clocked=[],event_order=[])

    def run(i,z,filename=None,clock=False):
        assert rpc(engine,"set_policy",z)==z
        assert common.rpc(engine,"select_mix_norm","rowparity")=="rowparity"
        assert rpc(engine,"select",ARM)
        if filename:
            assert common.rpc(engine,"start_native_profile","/work/"+filename)==0
        if clock:
            assert clocks and not filename and z<2
            assert rpc(engine,"event_begin",z)
        try:
            row,_=common.natural_request(engine,params,cases[i][2][1])
        except BaseException:
            if clock: rpc(engine,"event_cancel",z)
            raise
        finally:
            if filename:
                assert engine.collective_rpc("stop_native_profile",timeout=360)==[0]
        event=dict(events=rpc(engine,"event_end",z)) if clock else {}
        actual=rpc(engine,"finish")
        counts=rpc(engine,"check_policy",z)
        assert counts==([0,0] if z<2 else [6096,0] if z==2 else [0,6096])
        assert actual==observed[i,ARM]["ffn"]
        for name in ("input_hash","output_hash"):
            assert row[name]==observed[i,ARM][name]==observed[i,"s296"][name]
        a=row["audit"]
        assert a["ffn_graph"]==selected and a["mix_norm"]["mode"]=="rowparity"
        validate(row)
        bind(ARM,report,plan,a)
        system_study.hit_proof(a,report["dataflow"],report["expert_proof"])
        system_study.mix_stamp(report,a)
        out["matched"]+=1
        return dict(prompt=i,policy=z,counts=counts,graph=a["ffn_graph"],**event,
                    replays=a["graph_replays"],file=filename,
                    **{k:row[k] for k in ("prefill_s","decode_s","wall_s")})

    dest=Path("ffn-choice.json")
    for z in (2,3):
        out["stamps"].append(run(0,z))
    if clocks:
        from ffn_replay_clock import sequence
        # Both paths primed. Timed clock rows include no first-use allocation.
        out["warm_event"]=[run(0,z,clock=True) for z in (0,1)]
    for i in range(len(cases)):
        for z,clock in (sequence(i) if clocks else [(z,False) for z in order(i)]):
            out["clocked" if clock else "rows"].append(run(i,z,clock=clock))
            if clocks: out["event_order"].append([i,z,clock])
        common.publish(dest,out)
        print("M196",i,out["matched"],flush=True)
    for z in (3,2):
        out["stamps"].append(run(15,z))
    assert {c[2][0] for c in cases[:3]}=={"squad","lookup","hotpot"}
    for i in range(3):
        for z in (i%2,1-i%2):
            out["traces"].append(run(i,z,f"ffn-choice-{z}-dev{i}.trace.json"))
    assert out["matched"]==(140 if clocks else 74)
    out["verified"]=True
    common.publish(dest,out)
