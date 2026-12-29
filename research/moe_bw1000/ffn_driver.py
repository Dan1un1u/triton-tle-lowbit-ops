"""Bind the research payload only after the original S296 shadow gates have passed."""
import hashlib
import json
from pathlib import Path
import statistics

import pv_common as common
import pv_model


def rpc(engine,what,arm="s296"):
    value,=engine.collective_rpc("research_experts",args=(what,arm),timeout=600)
    return value


def validate(row):
    audit=row["audit"]
    assert audit["graph_replays"]==127 and audit["pv"]["calls"]==192
    assert [v for v in audit["scheduled_items"] if v>1]==[8192]*4
    assert audit["decode_mv"]["modes"]["gate"]==87
    assert audit["decode_pages"]["choice"]=="flip8"
    assert audit["pv"]["refinement"]["sha256"]=="e1dd7b29af3954767b18752bee6cff9e48b8169d1fcc49983c94457b59975b6e"
    assert audit["wave_tail"]["mode"]==31 and audit["wave_tail"]["calls"]==48
    assert audit["producer"]["method"]=="dpp16"
    assert all(not audit[name]["shadow"] for name in ("hidden_qkv","norm_router","wave_tail"))
    assert audit["expert_next"]["calls"]==dict(pack4_kn=192)


def paired_stamps(record):
    """Adapt the frozen solo verifier to two arms sharing a single engine."""
    import system_study as verifier
    original=verifier.mix_stamp
    control=record["ffn_norm_proof"]
    # Delegate each sample to the unchanged handoff check with its own mode.
    # An idle observer still reports a verified digest and zero dispatches.
    def mix_stamp(run,audit):
        assert run is record and "mix_reference" not in run
        mode=audit["mix_norm"]
        if mode["mode"]=="split":
            assert mode==dict(mode="split",calls=0,final=0,verified=True,code=control["code"])
            assert audit["mixer"]["calls"]==192
            return original(run,{k:v for k,v in audit.items() if k!="mix_norm"})
        assert mode["mode"]=="rowparity"
        return original(dict(run,mix_reference=control),audit)
    verifier.mix_stamp=mix_stamp


def capture(engine,report,plan):
    # This one request copies private tensors. Never include it in a latency estimate.
    assert rpc(engine,"capture")
    row=common.sample_request(engine,common.inputs()[0],common.sampler(),-2)
    rec=rpc(engine,"finish")
    validate(row)
    audit=row["audit"]
    rec["stamps"].update(gate=audit["expert_next"]["code"]["pack4_kn"],mix=audit["mixer"]["code"])
    rec.update(profile="s296",graph_replays=127,reference=plan["ref"]["source"],
               pv=report["binary"],dataflow=report["dataflow"])
    common.publish(Path("moe-input/index.json"),rec)
    common.publish(Path("untimed.json"),dict(untimed=True,audit=audit,record=rec))
    report.update(arm="capture",capture_only=True,complete=True)
    common.publish(Path("requests.json"),report)


def trial(engine,report,args,plan):
    arms=plan["arms"]
    prompt=common.inputs()[0]
    natural=args.natural
    params=common.sampler(natural)
    if natural:
        cases,grade=common.read_inputs(args.shards,args.limit)
        report.update(case_set=common.CASE_HASH,shards=args.shards)
        if plan.get("panel"):
            import unseen
            assert unseen.digest(Path("/unseen/panel.json"))==plan["panel"]
            assert unseen.digest(Path("unseen.py"))==plan["reader"]
            report.update(source_set=common.CASE_HASH,case_set=plan["panel"],
                          independent=unseen.PROTOCOLS[plan["panel"]])
        report["sampling"]=dict(temperature=params.temperature,min_tokens=params.min_tokens,
                                max_tokens=params.max_tokens,ignore_eos=params.ignore_eos)
    else:
        cases=[None]*args.rounds
    report.update(arm="ffn",arms=arms,ffn_proof=plan.get("proof"),order="alternating")
    assert 1<=len(arms)<=2
    cross=any(a.endswith("+cross") for a in arms)
    if cross:
        assert common.rpc(engine,"select_mix_norm","shadow")=="shadow"
        shadow=(common.natural_request(engine,params,prompt)[0] if natural else
                common.sample_request(engine,prompt,params,-5))
        validate(shadow)
        control=report["ffn_norm_proof"]=shadow["audit"]["mix_norm"]
        assert control==dict(mode="shadow",calls=188,final=4,changes=[0,0,0],verified=True,
                             code=plan["proof"]["norm"]["rowparity"])
    for i in range(-2,len(cases)):
        for arm in (arms if i%2==0 else reversed(arms)):
            if cross:
                mode="rowparity" if arm.endswith("+cross") else "split"
                assert common.rpc(engine,"select_mix_norm",mode)==mode
            if arm!="s296": assert rpc(engine,"select",arm)
            if natural:
                item=cases[i][2] if i>=0 else None
                row,ids=common.natural_request(engine,params,item[1] if item else prompt)
                if item:
                    row.update(shard=cases[i][0],index=cases[i][1],domain=item[0],score=grade(item,ids))
            else:
                row=common.sample_request(engine,prompt,params,i)
            if arm!="s296":
                obs=rpc(engine,"finish")
                assert obs["arm"]==arm and obs["calls"]==192
                assert obs["binaries"]==plan["proof"]["binaries"][arm]
                if arm.removesuffix("+cross") in ("bucket","bucket_maps"):
                    assert obs["route_sha256"]==plan["proof"]["libraries"]["ffn_route"]
                row["ffn"]=obs
            if cross:
                hit=row["audit"]["mix_norm"]
                assert hit["verified"] and hit["mode"]==mode and hit["code"]==control["code"]
                assert hit["calls"]==(188 if mode=="rowparity" else 0)
            row.update(pair=i,arm=arm)
            validate(row)
            report["warmup" if i<0 else "samples"].append(row)
            print(arm,i,*(round(row[k],6) for k in ("prefill_s","decode_s","wall_s")),flush=True)
        if i<4 or i%8==7: common.publish(Path("requests.json"),report)
        if natural and i==15:
            for arm in arms:
                taken=[r["score"]["response_tokens"] for r in report["samples"] if r["arm"]==arm]
                if all(n==128 for n in taken):
                    raise RuntimeError("Check EOS handling before continuing natural generation")
    report["median"]={a:{k:statistics.median(s[k] for s in report["samples"] if s["arm"]==a)
                         for k in ("prefill_s","decode_s","wall_s")} for a in arms}
    report["complete"]=True
    common.publish(Path("requests.json"),report)


def profile_pair(engine,report,plan):
    """Extra untimed inferences with no module wrapper changes or graph recapture."""
    import system_study
    assert report["complete"] and not report["natural"]
    proof=[]
    for j,arm in enumerate(plan["arms"]):
        if "ffn_norm_proof" in report:
            mode="rowparity" if arm.endswith("+cross") else "split"
            assert common.rpc(engine,"select_mix_norm",mode)==mode
        if arm!="s296": assert rpc(engine,"select",arm)
        filename=f"ffn-{j}.trace.json"
        assert common.rpc(engine,"start_native_profile","/work/"+filename)==0
        try:
            row=common.sample_request(engine,common.inputs()[0],common.sampler(),-6-j)
        finally:
            assert engine.collective_rpc("stop_native_profile",timeout=360)==[0]
        if arm!="s296":
            expected=next(r["ffn"] for r in report["samples"] if r["arm"]==arm)
            assert rpc(engine,"finish")==expected
        validate(row)
        system_study.hit_proof(row["audit"],report["dataflow"],report["expert_proof"])
        system_study.mix_stamp(report,row["audit"])
        proof.append(dict(arm=arm,file=filename,profiled=row))
    common.publish(Path("paired-profiles.json"),dict(separate=True,runs=proof))


def measure(engine,report,args):
    plan=json.loads(Path("ffn-plan.json").read_bytes())
    assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in plan["overlay"].items())
    assert args.mv_gate==87 and args.decode_pages=="flip8" and args.qkv_layout=="dpp16"
    assert args.hidden_qkv and args.norm_router and args.wave_tail and args.o_rows
    assert report["dataflow"]=="1153/256/pack4_kn" and args.prefill_map
    assert report["binary"]=="741bee7b8affb4a624b9a06182369ccb2fe346d814175fac6506693b58572236"
    if plan["task"]=="capture":
        return capture(engine,report,plan)
    assert not args.timeline or plan["arms"]==["s296"]
    trial(engine,report,args,plan)
    if "ffn_norm_proof" in report: paired_stamps(report)
    if plan["profile_pair"]: profile_pair(engine,report,plan)


if __name__=="__main__":
    import vllm
    original=vllm.LLM
    def extended(**opts):
        assert opts["worker_cls"]=="decode_bridge.PageWorker"
        assert opts["worker_extension_cls"]=="decode_bridge.PageAudit"
        opts["worker_extension_cls"]="ffn_rpc.PageAudit"
        if json.loads(Path("ffn-plan.json").read_bytes()).get("trace_decode"):
            print("UNTIMED ffn_collect.PageWorker adds a graph observer",flush=True)
            opts["worker_cls"]="ffn_collect.PageWorker"
        return original(**opts)
    vllm.LLM=extended
    pv_model.measure=measure
    pv_model.main()
    # Only written after every original post-measurement production check.
    source=Path("requests.json")
    common.publish(Path("ffn-receipt.json"),dict(sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                             complete=True))
