"""M192. Balanced 2 x 2 dev crossover, two independent captures per Decode arm.

The original S296 request and the non-Top8 request are run first via trial().
Each of the eight combinations that follow must emit those very same tokens.
Only numeric indices are exported. No observations may enter qualification.
"""
from pathlib import Path

PRES=("p_u1+cross","p_top8+cross")


def order(index):
    return [(index+shift)%8 for shift in (0,1,7,2,6,3,5,4)]


def collect(engine,report,args,plan,rpc,validate,bind,audit_examples):
    import pv_common as common
    import system_study
    from ffn_product_link import GRAPH_ORDER,capture_slots

    assert report["complete"] and report["natural"] and plan["audit_dev"]
    assert plan["arms"]==["s296",PRES[0]] and not plan.get("panel")
    assert plan["mirror_product"] and plan["packed_decode"]==164
    assert report["ffn_graphs"]["capture_slots"]==capture_slots(False)
    cases,_=common.read_inputs(args.shards,args.limit)
    assert len(cases)==16
    observed={(x["pair"],x["arm"]):x for x in report["samples"]}
    assert len(observed)==32
    proof=plan["proof"]
    assert proof["binaries"][PRES[0]]==proof["binaries"][PRES[1]]
    params=common.sampler(True)
    result=dict(diagnostic=True,regimes=GRAPH_ORDER,rows=[],probed=0,
                verified=False,matched=0,order="eight-period",graph_id=report["ffn_graphs"]["id"],
                op_sha256=proof["sha256"],top8=proof["libraries"]["ffn_top8"])

    def request(i,cell,verify=False):
        slot=cell%4+1
        arm=PRES[cell//4]
        chosen=rpc(engine,"graph",slot)
        assert chosen==dict(mode="rgt",slot=slot,proof=result["graph_id"])
        assert common.rpc(engine,"select_mix_norm","rowparity")=="rowparity"
        assert rpc(engine,"verify" if verify else "select",arm)
        row,_=common.natural_request(engine,params,cases[i][2][1])
        actual=rpc(engine,"finish")
        assert actual["arm"]==arm and actual["calls"]==192
        assert actual["binaries"]==proof["binaries"][arm]
        assert actual["route_sha256"]==proof["libraries"]["ffn_route"]
        if arm==PRES[1]:
            assert actual["selection"]==dict(variant=8,calls=192,checked=192 if verify else 0,
                                            sha256=result["top8"])
        else:
            assert "selection" not in actual and actual==observed[i,arm]["ffn"]
        if verify:
            assert actual["verified"]["untimed"] and actual["verified"]["launches"]==192
            assert actual["verified"]["reference"]=={k:proof["binaries"]["s296"][k] for k in ("gate","down")}
        for k in plan["arms"]:
            for prop in ("input_hash","output_hash"):
                assert row[prop]==observed[i,k][prop]
        a=row["audit"]
        assert a["ffn_graph"]==chosen and a["mix_norm"]["mode"]=="rowparity"
        validate(row)
        bind(arm,report,plan,a)
        system_study.hit_proof(a,report["dataflow"],report["expert_proof"])
        system_study.mix_stamp(report,a)
        return dict(prompt=i,cell=cell,arm=arm,slot=slot,replays=a["graph_replays"],
                    **{k:row[k] for k in ("prefill_s","decode_s","wall_s")})

    for example in audit_examples(cases):
        request(cases.index(example),4,True)
        result["probed"]+=1
    for i in range(16):
        for cell in order(i):
            result["rows"].append(request(i,cell))
            result["matched"]+=1
        common.publish(Path("ffn-factor.json"),result)
        print("M192",i,result["matched"],flush=True)
    result["verified"]=True
    common.publish(Path("ffn-factor.json"),result)
