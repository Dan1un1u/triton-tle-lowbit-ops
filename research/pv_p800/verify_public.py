"""Recalculate the public timing tables, policy linkage and precision checks.

Only de-identified measurement summaries are used. This cannot reproduce the
actual device math, the independently stored ground truths or the task scores
from generated text. For those checks use the private inputs and replay_case.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

from evidence import read, EARLY, LONG, FROZEN
from fixed_report import summarize as summarize_fixed
from prepare_cases import ORDERED_INPUTS
from replay_case import PLANS
from stage_results import summarize as summarize_stage

ROOT=Path(__file__).resolve().parent/"evidence"
REQUESTS=384
VALUES=8192*32*128


def match(x,y,key=""):
    if isinstance(x,dict):
        assert isinstance(y,dict) and set(x)==set(y),key
        for tag,u in x.items():
            match(u,y[tag],key+"/"+tag)
    elif isinstance(x,(list,tuple)):
        assert len(x)==len(y),key
        for i,(u,v) in enumerate(zip(x,y)):
            match(u,v,key+f"/{i}")
    elif isinstance(x,float):
        assert isclose(x,y,rel_tol=1.e-8,abs_tol=1.e-10),(key,x,y)
    else:
        assert x==y,(key,x,y)


def check_policy(tag,record,src):
    recipe=record["recipe"]
    commit,config=PLANS[recipe["case"]]
    assert recipe["commit"]==commit and recipe["options"]==config
    form=record["formal"]
    assert recipe["board"]==form["board"]==src["board"]
    assert form["mode"]==src["mode"]=="FULL_DECODE_ONLY"
    assert form["version"]==src["version"] and src["n"]==REQUESTS
    if tag in ("bf16","w8a8"):
        assert tag==recipe["case"] and "k640" not in src
        return
    assert form["k640"]==src["k640"] and form["launches_per_request"]==LONG
    assert form["early_per_request"]==EARLY
    if tag=="frozen":
        assert recipe["case"]=="frozen" and form["k640"]==FROZEN
        return
    policy=form["pv_dispatch"]
    assert policy==src["pv_dispatch"] and policy["layout"]=="window12x2"
    assert policy["policy"]==int(config.split("--policy ")[1].split()[0])
    assert len(policy["per_layer"])==48
    assert all(len(v)==4 for v in policy["per_layer"])
    assert bool(policy.get("merge"))==("--merge-repairs" in config)
    assert bool(policy.get("targeted"))==("--targeted 8" in config)
    assert bool(policy.get("bind_rows"))==("--bind-rows" in config)
    assert bool(policy.get("guard_overlap"))==("--guard-overlap" in config)
    if tag.endswith("0"):
        assert not any(any(v) for v in policy["per_layer"]) and policy["policy"]==24
    else:
        expected=32 if recipe["case"] in ("refit192","drain-refit") else 29
        assert any(any(v) for v in policy["per_layer"]) and policy["policy"]==expected
        if "--p-target 192" in config and "--drain" not in config:
            # Saturation changes the compiled multiplier, independent of the control words.
            assert form["k640"]=="c08e4aacf5bc98909feb4dedb83b992ead2f22e5290ce32bed73e9bbdf1e4d43"
    for ctx in ("four-0","tail-47"):
        for q in record[ctx]["by_context"].values():
            assert 0<=q["pytorch"]["l2"]<.01 and q["pytorch"]["checked_values"]==VALUES
    assert form["k640"]==record["binary"]


def check_impl(blocks,limit):
    assert set(blocks)=={"8192","16384","24576","32768"}
    for v in blocks.values():
        assert 0<=v["max_impl"]<=v["worst_head"]<limit
        assert v["layers"]==48 and v["checked"]==48*VALUES
    return max(v["max_impl"] for v in blocks.values())


def check_witness(folder,tag,rec,src,obs,*,complete):
    policy=src["pv_dispatch"]["policy"]
    s=read(folder/f"shadow-{tag}.json")
    assert s["binary"]==src["k640"] and s["timed_source"]==src["source"]
    assert s["requests"]==REQUESTS and s["policy"]==policy and s["untimed"]
    assert s["all"]["rows"]==96*REQUESTS and s["nonzero_budgets"]["rows"]>0
    q=s["per_request"]
    assert len(q)==REQUESTS and s["ordered_inputs"]==ORDERED_INPUTS
    assert all(v["power"]>0 and v["sse"]>=0 and 96<=v["slot"]<192 for v in q)
    match((sum(v["sse"] for v in q)/sum(v["power"] for v in q))**.5,s["all"]["pooled_l2"])
    match(max(v["max_l2"] for v in q),s["all"]["max_l2"])
    assert sum(v["above"] for v in q)==s["all"]["over_budget"]
    assert sum(v["max_l2"]>=.01 for v in q)==s["all"]["requests_above"]
    assert s["all"]["different_plans"]==len(s["different_repairs"])
    assert s["all"]["mixed_repairs"]-s["all"]["float_repairs"]==sum(
        t["mixed"]-t["floating"] for t in s["different_repairs"])
    assert s["all"]["max_l2"]<.01 and not s["all"]["over_budget"],tag
    print(tag,"PV max/pooled L2",s["all"]["max_l2"],s["all"]["pooled_l2"],
          "above budget",s["all"]["over_budget"],"same output",s["identical_output_digests"])
    if not complete:
        return
    d=read(folder/"full_layers.json")[tag]
    assert d["k640"]==rec["binary"] and d["early"]==rec["formal"]["early_sha"]
    assert d["policy"]==policy and d["values_checked"]==192*VALUES
    assert d["plan"]==next(v for k,v in rec["recipe"]["modified"].items() if k.endswith("/p800_pv_config.hpp"))
    worst=check_impl(d["totals"],.01)
    print(tag,"PyTorch max layer L2",worst,"headwise PV max",d["maximum_head_pv"])
    spots=read(folder/f"qa_{tag}.json")
    assert spots["binary"]==src["k640"] and spots["timed_source"]==src["source"]
    assert spots["untimed"] and set(spots["results"])=={"squad","lookup","hotpot"}
    witness=folder/f"head_risk_{tag}.json"
    if witness.is_file():
        from group_sensitivity import decoded, compute as check_heads
        pack=read(witness)
        assert decoded(src["pv_dispatch"])==pack["records"]["counts"]
        match(check_heads(pack["records"],d,spots),pack["summary"])
    for name,q in spots["results"].items():
        meta=next(r["meta"] for r in obs if r["meta"]["domain"]==name)
        assert meta["shard"]==0 and q["input_hash"]==meta["input_hash"] and q["index"]==meta["index"]
        assert q["plan"]==d["plan"] and q["early"]==d["early"]
        print(tag,name,"PyTorch max layer L2",check_impl(q["blocks"],.01),"same output",q["same_output"])


def check_panels(folder, ledger):
    from statistics import median
    from drain_report import summarize, PRIMARY, EXTRA
    from saturation_summary import TARGETS, ARMS, combine, TASKS
    d=read(folder/"drain.json")
    safe=read(folder/"full_layers.json")["safe"]
    assert d["matched_stack"]==safe["source"]
    sym=d["base"]["symbols"]
    assert len(set(sym.values()))==3 and sym["ordinary"]==safe["k640"]
    for key,order in (("base",PRIMARY),("extra",EXTRA)):
        b=d[key]
        assert set(b["symbols"])==set(order)
        for tag in ("ordinary","stream"):
            assert b["symbols"][tag]==sym[tag]
        assert b["board"]==d["base"]["board"]
        assert [(v["input"],v["repairs"]) for v in b["records"]]==[
            (v["input"],v["repairs"]) for v in d["base"]["records"]]
        match(summarize(b["records"],order),b["summary"])
    copy=read(folder/"drain_replica.json")
    assert copy["matched_stack"]==d["matched_stack"]
    for key,order in (("base",PRIMARY),("extra",EXTRA)):
        e,b=copy[key],d[key]
        assert e["source"]!=b["source"] and e["symbols"]==b["symbols"] and e["board"]==b["board"]
        assert [(r["index"],r["input"],r["repairs"]) for r in e["records"]]==[
            (r["index"],r["input"],r["repairs"]) for r in b["records"]]
        match(summarize(e["records"],order),e["summary"])
    for tag,src in ledger["sources"].items():
        if tag in ("drain","drain0","early-flags","early-flags0"):
            assert src["k640"]==sym["stream"]
        elif tag in ("safe","safe0","fusion","fusion0","targeted","targeted0","bound","bound0"):
            assert src["k640"]==sym["ordinary"]
    t=read(folder/"saturation.json")
    assert set(t["symbols"])==set(TARGETS) and t["symbols"]["127"]==sym["ordinary"]
    assert set(t["records"])==set(TASKS)
    cpu="cpu_reference" in t
    rows=[]
    for task in sorted(TASKS):
        block=t["records"][task]
        assert [r["index"] for r in block]==list(range(96,192))
        for r in block:
            assert set(r["arms"])==set(TARGETS) and r["power"]>0
            j=r["index"]%len(ARMS)
            assert tuple(r["timing"])==ARMS[j:]+ARMS[:j]
            for trial in r["timing"].values():
                x=trial["samples_ms"]
                assert len(x)==9 and 0<min(x)<=max(x)<100 and median(x)==trial["ms"]
        match(combine(block,cpu),t["domains"][task])
        rows.extend(block)
    assert len({r["source"] for r in rows})==len(rows)==288
    for ctx,subset in (("24576",[r for r in rows if r["index"]<144]),
                       ("32768",[r for r in rows if r["index"]>=144])):
        match(combine(subset,cpu),t["per_context"][ctx])
    match(combine(rows,cpu),t["all"])
    print("Verified 96 layers in two writeback trials, 288 layers in the clipping sweep")
    path=folder/"p192_dev.json"
    if path.exists():
        from dev_pair import check as check_p192
        audit=read(path)
        match(check_p192(audit["ledger"],ledger), audit["summary"])
    path=folder/"p192_shadow.json"
    if path.is_file():
        from quant_link import compute as match_scores
        trial=read(path)
        match(match_scores(read(folder/"p192_dev.json")["ledger"],trial["witnesses"]),trial["summary"])
    path=folder/"refit_compare.json"
    if path.is_file():
        from refit_compare import check as compare_multiplier
        trial=read(path)
        match(compare_multiplier(trial["ledger"],read(folder/"p192_dev.json")["ledger"],trial["shadow"]),
              trial["summary"])
    for target in (127,192):
        path=folder/f"recovery_{target}.json"
        if path.is_file():
            from recovery_fit import summarize as validate_ratio
            curves=read(path)
            env=read(folder/"peak_envelope.json")
            assert curves["target"]==target
            assert curves["prior"]==env["source"][str(target)]
            for name,value in validate_ratio(curves).items():
                match(curves[name],value)
            baseline=next(z for z in curves["curves"] if z["ratio"]==1.)
            assert baseline["panels"]==env["fit"]["base" if target==127 else "alt"]["after_minimum"]
    for name in ("prefix_schedule","prefix_optima"):
        path=folder/(name+".json")
        if not path.is_file():
            continue
        from prefix_balance import summarize as validate_schedule, bounded_orders, descriptors
        alternate=name=="prefix_optima"
        data=read(path)
        assert [row["index"] for row in data["rows"]]==[0,2,4,10,14,18,30,47,48,50,52,58,62,66,78,95]
        assert len({row["source"] for row in data["rows"]})==16
        assert data.get("balance",False)==alternate
        if alternate:
            ref=read(folder/"prefix_schedule.json")
            for key in ("board","binary"):
                assert data[key]==ref[key]
            assert [r["source"] for r in data["rows"]]==[r["source"] for r in ref["rows"]]
        match(validate_schedule(data["rows"],bounded_orders if alternate else descriptors),data["summary"])
    path=folder/"window_pressure.json"
    if path.is_file():
        from window_pressure import combine as window_score, ARMS as variants, sizes
        data=read(path)
        assert data["binary"]==sym["stream"]
        block=data["records"]
        assert [(r["index"],r["input"]) for r in block]==[(r["index"],r["input"]) for r in d["base"]["records"]]
        for row in block:
            policy=sizes(8192*(1+row["index"]//48),row["intervals"])
            match(policy,row["panels"])
            assert all(0<=row["sse"][v] and row["repairs"][v]>=0 for v in variants)
            assert row["sse"]["zero"]==0 and row["power"]>0
            for v in variants:
                clock=row["samples"][v]
                assert len(clock)==9 and 0<min(clock)<=max(clock)<100.
                match(median(clock),row["ms"][v])
        for k,subset in (("all",block),("24576",block[:48]),("32768",block[48:])):
            match(window_score(subset),data["summary"][k])
        print("Verified isolated exposure on",len(block),"real layer states")
    path=folder/"drain_timelines.json"
    if path.is_file():
        trials=read(path)
        assert set(trials)=={"24","29"}
        base=trials["24"]
        for name,trial in trials.items():
            assert trial["binary"]==sym["stream"] and trial["policy"]==int(name)
            assert trial["graph_replays"]==127 and not trial["natural"]
            assert all(trial[k]==base[k] for k in ("request_sha","board","merge","targeted"))
            for label,expected in zip(("P1","P2","P3","P4","D"),(48,48,96,96,0)):
                phase=trial["phases"][label]
                assert phase["main"]["n"]==expected
                assert 0<=phase["main"]["ms"]<=phase["summed_kernel_ms"]+.01
                assert 0<phase["busy_ms"]<=phase["marked_ms"]+.05
    path=folder/"packing_interaction.json"
    if path.is_file():
        from packing_interaction import audit as packing_contrasts
        packed=read(path)
        assert packed["binaries"][0]==sym["stream"]
        assert packed["plans"][0]==ledger["sources"]["safe"]["pv_dispatch"]["per_layer"]
        match(packing_contrasts(packed,read(folder/"window_pressure.json"),read(folder/"fit192.json")),
              packed["summary"])
    path=folder/"window_model.json"
    if path.is_file():
        from window_model import aggregate as predict_ceiling
        windows=read(folder/"window_pressure.json")
        match(dict(predict_ceiling(windows["records"]),source=windows["source"]),read(path))
    path=folder/"guard_profile.json"
    if path.is_file():
        from guard_profile import verify as verify_guard
        from crossover_score import stamp
        traces=read(path)
        verify_guard(traces)
        detail=folder/"guard_intervals.json"
        if detail.is_file():
            from guard_intervals import audit as check_alignment
            measured=read(detail)
            match(check_alignment(measured["arms"],traces),measured["summary"])
        assert traces["drain"]["binary"]==sym["stream"]
        assert traces["drain"]["table"]==stamp(ledger["sources"]["safe"]["pv_dispatch"]["per_layer"])
    path=folder/"guard_joint.json"
    if path.is_file():
        from guard_joint import compute as check_timing
        linked=read(path)
        match(check_timing(linked["records"]),linked["summary"])
    path=folder/"timeline.json"
    if path.is_file():
        from phase_attribution import verify as check_sections
        check_sections(read(path),read(folder/"guard_profile.json"))
    path=folder/"guard_schedule.json"
    if path.is_file():
        from guard_summary import summarize as guard_score
        clocks=read(path)
        match(guard_score(clocks["records"]),clocks["summary"])
    path=folder/"write_repeat.json"
    if path.is_file():
        from write_repeat import compute, expected_inputs
        from crossover_score import stamp
        aa=read(path)
        assert aa["binaries"]==[sym["ordinary"],sym["stream"]]
        assert aa["table"]==stamp(ledger["sources"]["safe"]["pv_dispatch"]["per_layer"])
        assert [r["meta"] for r in aa["records"]]==expected_inputs(ledger,len(aa["records"])//6)
        match(compute(aa["records"]),aa["summary"])
        print("Verified writeback repeats for",len(aa["records"]),"requests")
    path=folder/"repeat_native.json"
    if path.is_file():
        from write_repeat import repeat_summary, expected_inputs
        pair=read(path)
        assert pair["w8a8"]["board"]==pair["drain"]["board"]
        assert pair["w8a8"]["binary"] is None and pair["drain"]["binary"]==sym["stream"]
        n=len(pair["w8a8"]["rows"])
        for tag in ("w8a8","drain"):
            series=pair[tag]
            assert [r["meta"] for r in series["rows"]]==expected_inputs(ledger,n//6)
            match(repeat_summary(series["rows"]),series["summary"])
        print("Verified independent no-switch repetitions for",n,"requests")
    path=folder/"page_order.json"
    if path.is_file():
        from page_order_score import compute as permuted_pages
        perm=read(path)
        assert perm["trial"]["queries"]==128
        match(permuted_pages(perm["trial"]),perm["summary"])
    path=folder/"guard_toggle.json"
    if path.is_file():
        from guard_toggle_score import compute as guard_delta
        from write_repeat import expected_inputs
        from crossover_score import stamp
        toggle=read(path)
        assert toggle["binary"]==sym["stream"]
        assert toggle["table"]==stamp(ledger["sources"]["safe"]["pv_dispatch"]["per_layer"])
        assert [r["meta"] for r in toggle["records"]]==expected_inputs(ledger,len(toggle["records"])//6)
        match(guard_delta(toggle["records"]),toggle["summary"])
    path=folder/"layout_audit.json"
    if path.is_file():
        from layout_report import compute as layout_stats
        from write_repeat import expected_inputs
        page=read(path)
        assert page["binary"]==sym["stream"]
        assert len(page["records"]) in (24,96)
        assert [x["meta"] for x in page["records"]]==expected_inputs(ledger,len(page["records"])//6)
        match(layout_stats(page["records"]),page["summary"])
    path=folder/"cycles.json"
    if path.is_file():
        from cycle_score import verify as check_cycles
        check_cycles(read(path),read(folder/"row_freedom.json"))
    path=folder/"omission.json"
    if path.is_file():
        from omission_score import evaluate as omission_summary
        proof=read(folder/"qa_drain.json")
        data=read(path)
        assert proof["binary"]==sym["stream"]==data["binary"]
        assert all(proof[k]==data[k] for k in ("board","source"))
        assert set(proof["results"])==set(data["domains"])
        for key,group in data["domains"].items():
            item=proof["results"][key]
            assert item["source"]==group["audit"] and item["input_hash"]==group["input_hash"]
        match(omission_summary(data),data["summary"])
    path=folder/"softmax.json"
    if path.is_file():
        from softmax_score import evaluate as score_softmax
        data=read(path)
        original=read(folder/"omission.json")
        assert all(data[k]==original[k] for k in ("board","binary","source","config"))
        assert set(data["domains"])==set(original["domains"])
        for key,group in data["domains"].items():
            paired=original["domains"][key]
            assert paired["audit"]==group["audit"] and paired["input_hash"]==group["input_hash"]
            assert len(group["records"])==len(paired["records"])
            for row,base in zip(group["records"],paired["records"]):
                assert all(row[k]==base[k] for k in ("index","source","pairs","checked"))
                assert all(abs(row[k]-base[k])<1.e-7 for k in ("l2","algorithm_l2"))
        match(score_softmax(data),data["summary"])
    for experiment in ("drain_cross","joint_cross"):
        joint=experiment=="joint_cross"
        path=folder/(experiment+".json")
        if not path.is_file():
            continue
        from drain_score import compute, ARMS, JOINT
        cross_arms=JOINT if joint else ARMS
        from crossover_score import stamp
        c=read(path)
        assert c["binaries"]==[sym["stream" if joint else "ordinary"],sym["stream"]]
        assert c["arm_order"]==cross_arms and len(c["records"])==REQUESTS
        assert c["suite"]==ORDERED_INPUTS
        for item,row in zip(c["records"],ledger["observations"]):
            assert item["input"]==row["meta"]["input_hash"] and item["domain"]==row["meta"]["domain"]
            if joint:
                assert [r["async_copies"] for r in item["arms"]]==[[0]*4,[0]*4,[48]*4,[48]*4]
        for policy,arm in (("24","safe0"),("29","safe")):
            assert c["tables"][policy]==stamp(ledger["sources"][arm]["pv_dispatch"]["per_layer"])
        match(compute(c["records"],joint),c["summary"])
        print("Verified",experiment,"on 384 matched requests")


def verify(folder,full):
    official=read(folder/"stage_fixed.json")
    audit=summarize_fixed(official["evidence"])
    match(official,audit)
    ledger=read(folder/"stage_ledger.json")
    inputs="".join(row["meta"]["input_hash"] for row in ledger["observations"])
    assert sha256(inputs.encode()).hexdigest()==ORDERED_INPUTS
    assert all(m["graph_replays"]==127 for r in ledger["observations"] for m in r["measurements"].values())
    assert list(ledger["sources"])==list(official["evidence"])
    for tag,src in ledger["sources"].items():
        rec=official["evidence"][tag]
        check_policy(tag,rec,src)
        if tag not in ("bf16","w8a8","frozen") and not tag.endswith("0"):
            check_witness(folder,tag,rec,src,ledger["observations"],complete=full)
    repetitions=folder/"controls_repeat.json"
    if repetitions.is_file():
        from repeat_baselines import compute, compare_natural
        comparison=read(repetitions)
        arm=comparison["summary"]["arm"]
        match(compute(official,comparison["fixed"],arm),comparison["summary"])
        if "natural" in comparison:
            match(compare_natural(ledger,comparison["natural"],arm),comparison["comparison"])
        print("Verified repeated baselines for",arm)
    if full:
        if (folder / "member.json").is_file():
            from member_rebuild import audit as audit_rebuild
            rebuild = read(folder / "member.json")
            arm = rebuild["pinned"]["recipe"]["case"]
            replayed = audit_rebuild(rebuild)
            if arm in ledger["sources"]:
                assert replayed["k640"] == ledger["sources"][arm]["k640"]
                assert replayed["pv_dispatch"] == ledger["sources"][arm]["pv_dispatch"]
            print("Verified independent clean research replay for", arm)
        if (folder / "serial.json").is_file():
            from serial_sweep import compare as ordered_comparison
            series = read(folder / "serial.json")
            match(ordered_comparison(series["records"], official), series["comparison"])
            print("Verified forward and reverse fixed runs in separate processes")
        check_panels(folder,ledger)
    replay=summarize_stage(ledger)
    match(read(folder/"stage.json"),replay)
    print("Verified",len(ledger["sources"]),"settings and 384 matched requests each")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--evidence",type=Path,default=ROOT)
    p.add_argument("--full",action="store_true",help="Include all-layer CPU audits and QA spot captures")
    args=p.parse_args()
    if not __debug__:
        raise SystemExit("Remove -O before verifying the evidence")
    verify(args.evidence,args.full)
