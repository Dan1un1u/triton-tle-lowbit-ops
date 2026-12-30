"""Lock a tested candidate before any held-out run. Only aggregate data leave the host."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean
import tally
from unseen import SEAL3, SEAL4, SEAL5
from next_stage import PRIMARY


def stamp(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def reserve(identity):
    """The original holdout was opened for M140, never for a later product."""
    if identity.get("packed_decode") in (160,164,168):
        assert identity["packed_decode"]==164
        if identity["candidate"] in ("p_issue+cross","p_duet+cross"):
            assert len(identity["issue"])==64
            return SEAL5
        assert "issue" not in identity
        assert identity["candidate"] in ("p_u1+cross","p_top8+cross")
        return SEAL4
    return SEAL3


def issue_signature(plan):
    """Bind the two loaded ELFs and the static schedule. Ignore load durations."""
    duet=plan["arms"]==["s296","p_duet+cross"]
    assert plan["issue_serving"] and (duet or plan["arms"]==["s296","p_issue+cross"])
    assert duet==("down_issue" in plan)
    assert not any(plan.get(k) for k in ("value_audit","device_crossover","event_audit","comparison","budget_grid",
                   "mirror_product","dev_crossover","candidate_first","standalone"))
    return projection_signature(plan["proof"]["binaries"],plan["gate_issue"],plan.get("down_issue"),
                                plan["proof"].get("wave_budget"))


def projection_signature(bins,x,down=None,wave_budget=None):
    """Recompute the signed image metadata also from an operator replay."""
    from ffn_issue_live import validate
    validate(x,{k:bins[k+"+cross"] for k in ("p_top8","p_issue")})
    fields=("before","after","code","input_code","lds","wave","vgprs","schedule")
    gate={k:x[k] for k in fields}
    if down is not None:
        from ffn_duet_live import validate as validate_down
        validate_down(down,{k:bins[k+"+cross"] for k in ("p_issue","p_duet")})
        obj=dict(gate=gate,down={k:down[k] for k in (*fields,"key","spills")})
        if wave_budget is not None:
            from ffn_budget import prove,program
            prove(wave_budget,bins["p_duet+cross"],{"rowparity":program("joint")})
            obj["wave_budget"]=wave_budget
        return stamp(obj)
    assert wave_budget is None
    assert "p_duet+cross" not in bins
    return stamp(gate)


def control_launch(plan,registered):
    """The fresh control processes get the fifth panel only after selection."""
    r=registered["identity"]
    assert plan["task"] in ("bf16","native") and plan["arms"]==["s296"]
    assert registered["primary"]==PRIMARY and registered["requests_per_set"]==384
    assert registered["require_s296_output_match"] and registered["allowed_capture_pairs"]==1
    assert reserve(r)==registered["independent"]==plan["panel"]==SEAL5
    assert plan["telemetry"] and not plan["audit_dev"]
    assert plan["ref"]["source"]==r["s296"]==tally.REVS["s296"]
    assert plan["study"]["source"]==r["source"] and plan["study"]["tree"]==r["checkout_tree"]
    assert plan["study"]["raw_sha256"]==r["raw_sha256"] and stamp(plan["overlay"])==r["overlay"]
    assert plan["launcher"]==r["launcher"] and plan["runner"]==r["runner"]
    return stamp(registered)


def prelaunch(plan,registered):
    """Abort before opening questions if any component has changed since lock."""
    r=registered["identity"]
    assert reserve(r)==registered["independent"] and reserve(r) in (SEAL4,SEAL5)
    if registered["independent"]==SEAL5:
        assert issue_signature(plan)==r["issue"]
    else:
        assert not (plan.get("issue_serving") or plan.get("gate_issue") or plan.get("down_issue"))
    assert registered["primary"]==PRIMARY and registered["requests_per_set"]==384
    assert registered["require_s296_output_match"] and registered["allowed_capture_pairs"]==1
    assert plan["task"]=="natural" and plan["arms"]==["s296",r["candidate"]]
    assert plan.get("panel",PRIMARY) in (PRIMARY,registered["independent"])
    assert plan["packed_decode"]==r["packed_decode"]==164
    assert not (plan.get("mirror_product") or plan["candidate_first"] or plan["standalone"])
    assert plan["pool_pairs"]==1 and plan["decode_pair"]==r["decode_pair"]=="rgt"
    assert plan["ref"]["source"]==r["s296"]==tally.REVS["s296"]
    assert plan["study"]["source"]==r["source"] and plan["study"]["tree"]==r["checkout_tree"]
    assert plan["study"]["raw_sha256"]==r["raw_sha256"] and stamp(plan["overlay"])==r["overlay"]
    assert plan["proof"]["sha256"]==r["op"] and stamp(plan["proof"]["binaries"])==r["code"]
    assert plan["proof"]["libraries"]==r["hip"]
    assert plan["decode_checked"]["sha256"]==r["decode"]
    assert plan["decode_checked"]["compact"]["sha256"]==r["shared"]
    assert plan["launcher"]==r["launcher"] and plan["runner"]==r["runner"]
    return stamp(registered)


def identity(plan,run):
    """Shared parts of fully independent fixed, development and evaluation jobs."""
    assert not (plan.get("value_audit") or plan.get("device_crossover") or run.get("timing_ineligible"))
    base,name=plan["arms"]
    extras={}
    if plan.get("gate_issue") or plan.get("down_issue") or plan.get("issue_serving") or name in ("p_issue+cross","p_duet+cross"):
        assert plan.get("issue_serving"),"M197 crossover is diagnostic only"
        extras["issue"]=issue_signature(plan)
    assert base=="s296" and name.endswith("+cross")
    assert plan["study"]["verified"] and plan["study"]["extra_files"]==0
    assert plan["ref"]["source"]==tally.REVS["s296"] and plan["ref"]["verified"]
    assert plan["pool_pairs"]==1 and not (plan["standalone"] or plan["candidate_first"])
    assert plan["telemetry"] and plan["decode_pair"]=="rgt"
    assert run["graph_replays"]==127 and run["commit"]==plan["study"]["source"]
    h=run["decode_capture"]
    assert h["distinct_pool"] and h["decode_validation"]==plan["decode_checked"]["sha256"]
    assert h["counts"]==dict(r=48,g=48,t=48)
    dv=plan["decode_checked"]
    mode=plan["packed_decode"]
    assert mode==h["overrides"]["tail"]["mode"]==dv["compact"]["mode"]
    assert run["proof"]==plan["proof"]["sha256"]
    return dict(s296=plan["ref"]["source"],candidate=name,source=run["commit"],
        checkout_tree=plan["study"]["tree"],raw_sha256=plan["study"]["raw_sha256"],
        overlay=stamp(plan["overlay"]),launcher=plan["launcher"],runner=plan["runner"],
        packed_decode=mode,decode_pair=plan["decode_pair"],op=run["proof"],
        decode=dv["sha256"],shared=dv["compact"]["sha256"],code=stamp(plan["proof"]["binaries"]),
        overrides=stamp(h["overrides"]),packing=h["packing"]["panel"],
        hip=plan["proof"]["libraries"],**extras)


def evidence(path):
    plan=tally.read(path/"ffn-plan.json")
    screen=tally.screen(path/"requests.json")
    return identity(plan,screen),plan,screen


def lock(fixed,development):
    selection,plan,a=evidence(fixed)
    same,trial,b=evidence(development)
    assert same==selection and a["bus"]==b["bus"]
    assert not any(v.get("mirror_product") or v.get("dev_crossover") for v in (plan,trial))
    assert plan["profile_pair"] and not a["natural"] and a["n"]>=12
    assert a["projection_audit"]["verified"]["bit_differences"]==0
    assert trial["audit_dev"] and b["natural"] and 8<=b["n"]<384 and not trial.get("panel")
    assert set(b["development_projections"])=={"lookup","squad","hotpot"}
    name=selection["candidate"]
    assert b["comparisons"][name]["identical_sequences"]==b["n"]
    for run in (a,b):
        assert run["comparisons"][name]["wall_s"]["mean_saved_ms"]>0
    return dict(identity=selection,precheck=dict(fixed=a["source"],development=b["source"],
            passed_prompts=b["n"],bus=a["bus"]),primary=PRIMARY,independent=reserve(selection),
            requests_per_set=384,allowed_capture_pairs=1,require_s296_output_match=True,
            target=2.1,notes="One locked arm. No subset selection. Report each panel separately.")


def validate_pair(pair,registered):
    current,plan,s=evidence(pair)
    assert registered["identity"]==current and s["natural"] and s["n"]==384
    assert not (plan["audit_dev"] or plan["verify_projection"] or plan["profile_pair"])
    key="independent" if "panel" in plan else "primary"
    assert registered[key]==plan.get("panel",PRIMARY)
    assert registered["primary"]==PRIMARY and registered["independent"]==reserve(current)
    if registered["independent"] in (SEAL4,SEAL5):
        assert plan["registration"]==prelaunch(plan,registered)
    assert registered["requests_per_set"]==s["n"] and registered["allowed_capture_pairs"]==1
    return key,s


def consistency(rows,base,case):
    """Order-stratified deltas and disjoint 16-request blocks; no prompt features."""
    assert len(base)==len(rows)==384
    assert all(a["request"]==b["request"] and a["domain"]==b["domain"]
               for a,b in zip(base,rows,strict=True))
    assert all(a["replay"]==127 and not a["forced"] for a in base+rows)
    out=dict(name=case,sequence_differences=sum(a["response"]!=b["response"]
             for a,b in zip(base,rows,strict=True)),timing={})
    for col in tally.T:
        t=[1000*(a[col]-b[col]) for a,b in zip(base,rows,strict=True)]
        chunks=[fmean(t[i:i+16]) for i in range(0,len(t),16)]
        out["timing"][col]=dict(order_means_ms=[fmean(t[i::2]) for i in (0,1)],
            blocks_of_16_ms=chunks,blocks_faster=sum(i>0 for i in chunks),mean_saved_ms=fmean(t))
    return out


def assess(registered,pair,bf16,native,out):
    key,s=validate_pair(pair,registered)
    if key=="independent" and registered[key]==SEAL5:
        for task,d in (("bf16",bf16),("native",native)):
            control=tally.read(d/"ffn-plan.json")
            assert control["task"]==task
            assert control["registration"]==control_launch(control,registered)
    name=registered["identity"]["candidate"]
    a=tally.read(bf16/"requests.json")
    assert a["aiter_prefill"]==192 and a["aiter_graph"]=={"1:10005+20000":48}
    assert a["solution"]=={"1":"10005+20000","8192":"13001+23001"}
    assert a["case_set"]==registered[key] and a["arm"]=="bf16"
    assert tally.read(native/"requests.json")["arm"]=="native"
    # These intermediate files contain per-request hashes. Keep them in a
    # restricted local directory on the machine that ran the experiments.
    tally.panel(pair/"requests.json",bf16/"requests.json",native/"requests.json",out)
    res=tally.read(out/"summary.json")
    rep=consistency(tally.read(out/(name+".json"))["rows"],
                    tally.read(out/"s296.json")["rows"],key)
    assert rep["sequence_differences"]==384-res["same_sequences"]
    assert s["comparisons"][name]["identical_sequences"]==res["same_sequences"]
    rep.update(protocol=stamp(registered),study=s["commit"],bus=s["bus"],summary=res,
               manifest=tally.read(out/"manifest.json"),replays=127,
               sequence_test=rep["sequence_differences"]==0,
               bf16={k:a[k] for k in ("aiter_prefill","aiter_graph","solution")})
    tally.save(out/"aggregate.json",rep)
    return rep


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    for task,fields in (("lock","fixed development output"),("assess","lock pair bf16 native output")):
        cmd=sub.add_parser(task)
        for f in fields.split(): cmd.add_argument(f,type=Path)
    a=p.parse_args()
    assert __debug__
    if a.command=="lock":
        item=lock(a.fixed,a.development)
        tally.save(a.output,item)
        print("candidate and protocol",item["identity"]["candidate"],stamp(item))
    else:
        rep=assess(tally.read(a.lock),a.pair,a.bf16,a.native,a.output)
        print(rep["name"],rep["sequence_differences"],rep["summary"]["engineering"])
