"""MoE experiments layered on the exact qualified S296 source tree.

Uses the handoff lock, device guards, image, runtime and device-local proofs.
The overlay only adds ffn_* files and a small, hashed experiment plan.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

LAB=Path(__file__).resolve().parent
ROOT=LAB.parents[1]
PV=LAB.parent/"bw1000_pv"
S296="bb1be271d6321ded5dea8f1c070b77fc6a4bc05d"
sys.path.insert(0,str(PV))
import next_run
import runner
import checkout_receipt
from ffn_recipe import EXACT,validate_grid,own_proof,COL_GATE,COL_DOWN


def parse(argv=None):
    # --decode is a literal lab argument, never short for the two model flags.
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--gpu",required=True)
    p.add_argument("--ref-src",type=Path,required=True,help="Clean worktree at "+S296[:8])
    p.add_argument("--root",type=Path,required=True,help="Directory of original S296 proofs")
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=Path,help="S296 MoE capture for operator benchmarks")
    p.add_argument("--arms",nargs="+",default=["s296"])
    p.add_argument("--op-proof",type=Path)
    p.add_argument("--rounds",type=int,default=8)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--panel",type=Path,help="New, pre-registered MoE holdout only")
    p.add_argument("--timeline",action="store_true")
    p.add_argument("--telemetry",action="store_true",help="Read-only host samples of the selected GPU")
    p.add_argument("--profile-pair",action="store_true",help="Two extra unscored fixed requests with device traces")
    p.add_argument("--verify-projection",action="store_true",help="Compare both live outputs at all 192 sites")
    p.add_argument("--audit-dev",action="store_true",help="Untimed all-layer checks on three development prompts")
    p.add_argument("--issue-serving",action="store_true",
                   help="Use the checked Gate image without the M197 crossover experiment")
    p.add_argument("--budget-grid",action="store_true",help="M251 same-program residency study")
    p.add_argument("--schedule-control",type=Path,
                   help="Cross a second, independently verified Gate/Down schedule on the same 16-case graph")
    p.add_argument("--value-audit",action="store_true",help="M191. Instrument both actual Decode graphs on 16 development prompts. Discard all timings")
    p.add_argument("--code-census",action="store_true",help="M194. Aggregate zero blocks on CPU after each M191 pair")
    p.add_argument("--common-zeros",action="store_true",help="M203. Bound static packing on development in worker memory")
    p.add_argument("--device-crossover",action="store_true",help="M196. Untimed qualification, same graph with a device policy word")
    p.add_argument("--event-audit",action="store_true",help="M211. Cross the same device choice with graph-external event markers")
    p.add_argument("--trace-decode",action="store_true",help="Add an untimed 127-step device ring to capture")
    p.add_argument("--trace-hidden",action="store_true",help="Also record the 47 MoE to next RMSNorm boundaries")
    p.add_argument("--trace-post",action="store_true",help="Save both pre-add inputs to the untimed post-Attention norm capture")
    p.add_argument("--decode-pair",choices=["duplicate","r","g","t","rg","rt","gt","rgt"],
                   help="Two complete graphs. r router, g Gate/TopK, t tail")
    p.add_argument("--solo-decode",choices=["r","g","t","rg","rt","gt","rgt"],
                   help="Independent candidate-only smoke test with one complete graph. Never scores a pair.")
    p.add_argument("--decode-proof",type=Path,help="M59 lab with both HIP libraries and graph validation")
    p.add_argument("--packed-decode",type=int,choices=(*range(60,80),160,164,168),
                   help="M109. Read the same Down weight panels as Prefill")
    p.add_argument("--compact-proof",type=Path,help="Paired tail, intermediate and full chain proof")
    p.add_argument("--mirror-product",action="store_true",help="Paired 16-case graph ABBA, product vs original M140")
    p.add_argument("--factorial-product",action="store_true",
                   help="Development-only Top8 x Decode 10/64 vs 13/164 balanced crossover")
    p.add_argument("--prior-first",action="store_true",help="Swap the physical capture order to BAAB while keeping slot IDs")
    p.add_argument("--selection-lock",type=Path,
                   help="Registered fixed and development proof required for a full product study")
    p.add_argument("--lab-compact-control",type=Path,
                   help="Use the two previously verified Decode ELFs as an additional probe control")
    p.add_argument("--release-row-control",action="store_true",
                   help="After verification in a new candidate-only worker, release the S296 Down copy")
    p.add_argument("--pack-per-layer",action="store_true",
                   help="Keep only one GPU layout even while loading. Requires the solo release check.")
    p.add_argument("--primary-replica",type=Path,nargs=3,metavar=("PAIR","REGISTRATION","LOCKED_TREE"),
                   help="Repeat an already completed primary evaluation in a fresh single-copy process")
    p.add_argument("--dev-crossover",type=Path,nargs=2,metavar=("PAIR","LOCKED_TREE"),
                   help="M155/M264. Cross two verified Prefills with two Decode graphs on 16 development prompts")
    p.add_argument("--candidate-first",action="store_true",
                   help="Capture the alternate Decode graph first. Logical slots and request order stay fixed.")
    p.add_argument("--pool-pairs",type=int,choices=(1,4),default=1,
                   help="Repeat fixed A/B in independent graph pools. Diagnostic only.")
    p.add_argument("--plan",action="store_true")
    p.add_argument("task",choices=["capture","lab","fixed","natural","bf16","native"])
    p.add_argument("extra",nargs=argparse.REMAINDER)
    a=p.parse_args(argv)
    if any(x.removesuffix("+cross") in COL_DOWN for x in a.arms):
        if a.task!="lab" or not {"s296","p_u1","p_top8"}<=set(a.arms) or set(a.arms)&COL_GATE.keys():
            p.error("Down column stores need the original Gate in a separate lab")
        for i in range(1,4):
            if ("p_dcol%db"%i in a.arms)!=("p_dcol%dd"%i in a.arms):
                p.error("Each Down store needs its normal compiler control")
    if any(x.removesuffix("+cross") in COL_GATE for x in a.arms):
        if a.task!="lab" or not {"s296","p_u1","p_issue","p_top8"}<=set(a.arms):
            p.error("Column permutations require a lab and the three existing projection controls")
        for i in range(4):
            if ("p_col%db"%i in a.arms)!=("p_col%dd"%i in a.arms):
                p.error("Each column store needs its own compiled control")
    if a.lab_compact_control and not (a.task=="lab" and "--decode" in a.extra and
            "--compact-tail" in a.extra and any(k in a.extra for k in ("--forward-product","--schedule-tail","--defer-routes"))):
        p.error("prior Decode control is only accepted by a packed product or scheduling probe")
    if "--defer-routes" in a.extra and not a.lab_compact_control:
        p.error("deferred outputs require a verified packed Decode control on the same input")
    issued_cross = bool(a.dev_crossover and a.arms==["s296","p_duet+cross"] and
                        a.packed_decode==164 and a.op_proof and a.decode_proof and a.compact_proof and
                        not any((a.selection_lock,a.issue_serving,a.value_audit,a.mirror_product,
                                 a.device_crossover,a.factorial_product,a.budget_grid,a.schedule_control)))
    if a.dev_crossover and not (
            a.task=="natural" and not a.panel and a.limit==16 and a.audit_dev and a.telemetry and
            ((a.arms==["s296","p_u1+cross"] and a.packed_decode==64) or issued_cross)
            and a.decode_pair=="rgt"
            and not (a.primary_replica or a.solo_decode or a.timeline or a.profile_pair)):
        p.error("crossover requires a verified development pair on the original 16 prompts")
    triple=(a.task=="fixed" and len(a.arms)==3 and a.arms[0]=="s296" and
            all(k.endswith("+cross") and k.removesuffix("+cross") in EXACT for k in a.arms[1:]))
    if a.task in ("natural","fixed") and len(a.arms)>2:
        if not triple or a.rounds<4 or a.rounds%2 or a.pool_pairs!=1 or a.candidate_first:
            p.error("Three arms require fixed ABC/CBA, two verified expert kernels and one shared candidate graph")
    required=1 if a.solo_decode else (3 if triple else 2)
    if a.task!="lab" and a.extra: p.error("extra arguments are for lab only")
    if a.pool_pairs>1 and (a.task!="fixed" or len(a.arms)!=2 or not a.decode_pair or
                           a.solo_decode or a.candidate_first or a.timeline or a.verify_projection or
                           a.rounds<4*a.pool_pairs or a.rounds%(2*a.pool_pairs)):
        p.error("pool sensitivity requires a balanced fixed run of two arms")
    if (a.trace_decode or a.trace_post) and a.task!="capture": p.error("instrument only the untimed capture")
    if a.trace_hidden and not a.trace_decode: p.error("--trace-hidden requires --trace-decode on capture")
    if a.primary_replica and not (a.solo_decode=="rgt" and a.task=="natural" and a.audit_dev
            and a.release_row_control and a.pack_per_layer and a.telemetry and not a.panel and a.limit==0):
        p.error("replica requires an audited original-panel solo rgt run with telemetry and per-layer packing")
    if a.solo_decode:
        if (a.task not in ("fixed","natural") or a.timeline or a.candidate_first or
                a.decode_pair or a.panel or a.profile_pair or len(a.arms)!=1 or a.arms[0]=="s296" or
                (a.task=="natural" and not (0<a.limit<384 or a.primary_replica))):
            p.error("standalone Decode is only for one candidate on fixed or development inputs")
        a.decode_pair=a.solo_decode
    elif a.decode_pair and (a.task not in ("fixed","natural") or a.timeline or a.arms[0]!="s296" or len(a.arms)>required):
        p.error("double capture requires S296 with at most one Prefill candidate")
    if a.decode_pair=="duplicate" and a.task!="fixed": p.error("duplicate is an A/A diagnostic")
    full_product=(a.task=="natural" and not a.limit and not a.primary_replica
                  and a.packed_decode in (160,164,168))
    held_control=False
    if a.panel:
        import unseen
        selected_panel=unseen.digest(a.panel/"panel.json")
        held_control=selected_panel==unseen.SEAL5 and a.task in ("bf16","native")
        if selected_panel==unseen.SEAL5 and not (held_control or (full_product and a.issue_serving)):
            p.error("the fifth panel is reserved for a locked experiment")
        if a.issue_serving and selected_panel!=unseen.SEAL5:
            p.error("do not re-use earlier panels for a new Gate schedule")
    if (full_product or held_control)!=bool(a.selection_lock):
        p.error("the complete product study requires --selection-lock")
    if full_product and not (a.packed_decode==164 and a.telemetry and not a.audit_dev
            and a.arms in (["s296","p_top8+cross"],["s296","p_u1+cross"],
                           ["s296","p_issue+cross"],["s296","p_duet+cross"])):
        p.error("unsupported product selection or missing telemetry")
    if any(x.removesuffix("+cross")=="p_top8" for x in a.arms):
        if a.task=="lab":
            if "p_u1" not in a.arms: p.error("p_top8 needs p_u1 as the projection control")
        elif a.arms[-1]!="p_top8+cross" or not (
                (a.task=="fixed" and a.verify_projection) or
                (a.task=="natural" and a.audit_dev and 3<=a.limit<384 and not a.panel) or
                full_product or (a.primary_replica and a.packed_decode==164)):
            p.error("p_top8 is diagnostic and requires a complete untimed selection audit")
    duet=any(x.removesuffix("+cross")=="p_duet" for x in a.arms)
    issued="p_duet+cross" if duet else "p_issue+cross"
    if a.budget_grid and not (duet and a.task=="natural" and a.audit_dev and a.limit==16
            and a.op_proof and a.decode_proof and a.compact_proof and not (a.value_audit or a.issue_serving
            or a.device_crossover or a.candidate_first or a.factorial_product or a.primary_replica or a.schedule_control)):
        p.error("the capacity study must run on a development pair and one proof")
    if a.schedule_control and not (duet and a.task=="natural" and a.audit_dev and a.limit==16
            and a.op_proof and a.decode_proof and a.compact_proof and not (a.value_audit or a.issue_serving
            or a.device_crossover or a.candidate_first or a.factorial_product or a.primary_replica)):
        p.error("schedule controls are restricted to p_duet development pairs")
    if a.issue_serving:
        expected=[issued] if a.solo_decode else ["s296",issued]
        if not (a.arms==expected and a.decode_pair=="rgt" and a.packed_decode==164
                and a.telemetry and a.pool_pairs==1 and not (a.mirror_product or a.dev_crossover
                    or a.device_crossover or a.value_audit or a.candidate_first)
                and ((a.task=="fixed" and a.verify_projection) or full_product or
                     (a.task=="natural" and a.audit_dev and (a.limit==16 or a.primary_replica)))):
            p.error("serving requires a checked, non-instrumented Gate pair or deployment replica")
    elif not issued_cross and (duet or any(x.removesuffix("+cross")=="p_issue" for x in a.arms)):
        if a.task=="lab":
            if not {"p_top8","p_u1","p_issue"}<=set(a.arms): p.error("issue study needs both routing controls")
            if duet and "p_duet" not in a.arms: p.error("use p_duet for lab controls")
        elif not (a.arms==["s296",issued] and a.decode_pair=="rgt"
                and not (a.panel or a.solo_decode or a.mirror_product or a.dev_crossover or a.selection_lock)
                and a.packed_decode==164 and a.telemetry and a.pool_pairs==1 and
                ((a.task=="fixed" and a.verify_projection) or (a.task=="natural" and a.audit_dev and a.limit==16))):
            p.error("issue replay uses only verified fixed or 16-case development calls")
    if a.candidate_first and (not a.decode_pair or a.panel or (a.task=="natural" and not 0<a.limit<384)):
        p.error("reversed capture is only for a two-graph diagnostic on fixed or development inputs")
    if a.decode_pair not in (None,"duplicate"):
        if len(a.arms)!=required or not a.decode_proof:
            p.error("bind the candidate and verified Decode chain")
    elif a.decode_proof:
        p.error("use --decode-proof with a Decode candidate")
    from ffn_recipe import physical
    if bool(a.packed_decode)!=bool(a.compact_proof):
        p.error("bind both the actual packed mode and its operator proof")
    if a.packed_decode in (160,164,168) and not (a.decode_pair=="rgt" and (not a.dev_crossover or issued_cross)
                                                and a.pool_pairs==1):
        p.error("the merged product requires both verified graph endpoints")
    if a.prior_first and not a.mirror_product: p.error("prior-first requires the four matched product captures")
    if a.factorial_product and not (a.mirror_product and a.packed_decode==164 and not a.prior_first):
        p.error("M192 needs the ordinary ABBA Decode captures and 164")
    if a.mirror_product and not (a.packed_decode in (160,164,168) and a.task=="natural"
            and not a.panel and a.limit==16 and a.arms==["s296","p_u1+cross"] and a.audit_dev
            and a.telemetry and not (a.solo_decode or a.timeline or a.profile_pair or a.candidate_first)):
        p.error("matched product run requires a fresh audited 16-prompt development pair")
    fixed_check=a.task=="fixed" and a.verify_projection
    natural_check=a.task=="natural" and a.audit_dev and (3<=a.limit<384 or bool(a.primary_replica)) and not a.panel
    if a.release_row_control and not (a.solo_decode and a.packed_decode and (fixed_check or natural_check)):
        p.error("single-copy requires a checked packed solo fixed or audited development run")
    if a.pack_per_layer and not a.release_row_control:
        p.error("per-layer packing requires the complete single-slot projection check")
    if a.task in ("fixed","natural"):
        try:
            mode=physical(a.arms,a.packed_decode)
        except ValueError as exc:
            p.error(str(exc))
        if mode and a.decode_pair not in ("t","rt","gt","rgt"):
            p.error("Down layout study requires a validated Decode slot with tail")
    elif a.packed_decode:
        p.error("use --packed-decode on a model run")
    if not 0<=a.limit<=384 or (a.limit and a.task not in ("natural","bf16","native")):
        p.error("Use limit only on development generation panels")
    if a.task in ("capture","bf16","native") and a.arms!=["s296"]: p.error("unexpected overlay")
    if len(set(a.arms))!=len(a.arms) or a.rounds<1: p.error("duplicate arms or zero rounds")
    if a.task=="lab" and not a.inputs: p.error("provide S296 capture with --inputs")
    if a.panel:
        if a.limit or a.task not in ("bf16","native","natural"): p.error("full holdout only")
        import unseen
        if selected_panel not in (unseen.SEAL3,unseen.SEAL4,unseen.SEAL5):
            p.error("do not reuse a S241/S296 qualification panel")
    if a.task in ("natural","fixed") and any(x!="s296" for x in a.arms) and not a.op_proof:
        p.error("bind a same-device verified operator result with --op-proof")
    if a.timeline and (a.task!="fixed" or a.arms!=["s296"]):
        p.error("this trace is for S296 only")
    if a.profile_pair and (a.timeline or a.task!="fixed" or len(a.arms)!=2):
        p.error("pair traces require a two-arm fixed replay")
    if a.verify_projection and (a.task!="fixed" or len(a.arms)!=required or
            EXACT.get(a.arms[-1].removesuffix("+cross"),(None,"s296"))[1]=="s296"):
        p.error("full projection replay requires the paired optimized Down path")
    if a.audit_dev and (not natural_check or len(a.arms)!=(1 if a.solo_decode else 2) or
                        EXACT.get(a.arms[-1].removesuffix("+cross"),(None,"s296"))[1]=="s296"):
        p.error("use --audit-dev only on the development subset with both optimized projections")
    if a.code_census and not a.value_audit: p.error("code census requires untimed M191")
    if a.common_zeros and not a.code_census: p.error("zero-group study requires the development census")
    if a.event_audit and not a.device_crossover:
        p.error("Replay clocks only run with a development device crossover")
    if a.device_crossover:
        from ffn_witness import permitted
        if not permitted(a) or a.value_audit or not a.telemetry:
            p.error("same-graph diagnostic requires a telemetry-enabled 16-prompt development run without an observer")
    if a.value_audit:
        from ffn_witness import permitted
        if not permitted(a): p.error("Decode value checks require two matched 16-prompt development captures")
    return a


def command(a):
    head=["--gpu",a.gpu,"--out",str(a.out.resolve())]
    if a.panel: head+=["--panel",str(a.panel.resolve())]
    if a.task=="lab":
        return head+["--inputs",str(a.inputs.resolve()),"moe",*a.extra]
    if a.task in ("bf16","native"):
        return head+["--inputs",str(a.cases.resolve()),a.task,"--natural"]+(["--limit",str(a.limit)] if a.limit else [])
    step="bridge-natural" if a.task=="natural" else "bridge-fixed"
    args=next_run.parser().parse_args([
        "--gpu",a.gpu,"--root",str(a.root),"--cases",str(a.cases),"--arm","panel",
        "--page","flip8","--policy","guard43","--gate","pack4_kn","--matched-controls",
        "--rank-gate","87","--qkv-layout","dpp16","--o-rows","--epilogues","hidden","router","tail",
        "--steps",step])
    (raw,),_=next_run.design(args)
    cmd=head+raw[raw.index("--out")+2:]
    if step=="bridge-fixed":
        if not a.timeline: cmd.remove("--timeline")
        cmd[cmd.index("--rounds")+1]=str(1 if a.task=="capture" else a.rounds)
    elif a.limit:
        cmd+=["--limit",str(a.limit)]
    return cmd


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def replica_binding(pair,registration,plan):
    # This is a post-selection deployment test. It must never unlock a new
    # holdout or qualify an operator variant with different generated code.
    import study_protocol
    receipt=json.loads(registration.read_bytes())
    kind,run=study_protocol.validate_pair(pair,receipt)
    assert kind=="primary" and run["n"]==384
    original=json.loads((pair/"ffn-plan.json").read_bytes())
    assert not plan.get("panel") and plan["arms"]==[receipt["identity"]["candidate"]]
    assert plan["packed_decode"]==original["packed_decode"]
    assert plan["decode_pair"]==original["decode_pair"]=="rgt"
    for key in ("binaries","libraries","norm"):
        assert plan["proof"][key]==original["proof"][key],key
    assert plan["proof"].get("wave_budget")==original["proof"].get("wave_budget")
    assert plan.get("encoding")==original.get("encoding")
    assert plan.get("issue_serving")==original.get("issue_serving")
    # ffn_driver has extra checks on the number of samples. All kernels,
    # quantization policies and runtime patches must have identical sources.
    assert plan["overlay"]==original["overlay"]
    assert plan["replica_checkout"]["source"]==receipt["identity"]["source"]
    assert plan["replica_checkout"]["tree"]==receipt["identity"]["checkout_tree"]
    assert plan["ref"]["source"]==original["ref"]["source"]==S296
    return dict(registration=digest(registration),primary=run["source"],
                identity=study_protocol.stamp(receipt["identity"]),count=384)


class Study:
    def __init__(self,a):
        self.args=a
        self.ref=a.ref_src.resolve()/"research/bw1000_pv"
        verify=checkout_receipt.check(a.ref_src,S296)
        revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        current=checkout_receipt.check(ROOT,revision)
        assert digest(runner.REPLAY)==digest(a.ref_src/runner.REPLAY.relative_to(ROOT))
        self.plan=dict(version=1,ref=verify,study=current,task=a.task,arms=a.arms,rounds=a.rounds,
                       launcher=digest(Path(__file__)),runner=digest(Path(runner.__file__)),
                       trace_decode=a.trace_decode,profile_pair=a.profile_pair)
        self.plan["verify_projection"]=a.verify_projection
        self.plan["trace_hidden"]=a.trace_hidden
        self.plan["trace_post"]=a.trace_post
        self.plan["audit_dev"]=a.audit_dev
        if a.issue_serving: self.plan["issue_serving"]=True
        if a.value_audit: self.plan["value_audit"]=True
        if a.code_census: self.plan["code_census"]=True
        if a.common_zeros: self.plan["common_zeros"]=True
        if a.event_audit: self.plan["event_audit"]=True
        self.plan["decode_pair"]=a.decode_pair
        if a.packed_decode: self.plan["packed_decode"]=a.packed_decode
        if a.release_row_control: self.plan["release_row_control"]=True
        if a.pack_per_layer: self.plan["pack_per_layer"]=True
        self.plan["candidate_first"]=a.candidate_first
        self.plan["standalone"]=bool(a.solo_decode)
        self.plan["pool_pairs"]=a.pool_pairs
        self.plan["telemetry"]=a.telemetry
        if a.prior_first: self.plan["prior_first"]=True
        if a.factorial_product: self.plan["factorial_product"]=True
        lab=LAB
        if a.primary_replica:
            pair,registration,locked=a.primary_replica
            source=json.loads(registration.read_bytes())["identity"]["source"]
            self.plan["replica_checkout"]=checkout_receipt.check(locked,source)
            lab=locked.resolve()/LAB.relative_to(ROOT)
        if a.dev_crossover:
            from study_protocol import evidence
            pair,locked=a.dev_crossover
            identity,old,prior=evidence(pair)
            assert prior["natural"] and prior["n"]==16 and old["audit_dev"] and not old.get("panel")
            assert old["arms"]==a.arms and old["packed_decode"]==a.packed_decode and old["decode_pair"]=="rgt"
            if a.packed_decode==164:
                assert old["issue_serving"] and old["proof"]["wave_budget"]["policy"]=="norm4-code3"
                assert old["encoding"]["name"]=="guarded" and not old.get("dev_crossover")
                assert old["gate_issue"]["schedule"]["cache_policy"]=="slc"
                assert old["down_issue"]["schedule"]["cache_policy"]=="slc"
                assert old["study"]["source"]==identity["source"]
                assert old["proof"]["sha256"]==digest(a.op_proof/"ffn-lab.json")
                assert old["decode_checked"]["sha256"]==digest(a.decode_proof/"ffn-dec-pair.json")
                assert old["decode_checked"]["compact"]["sha256"]==digest(a.compact_proof/"ffn-handoff.json")
            else:
                assert a.packed_decode==64
            assert prior["comparisons"][a.arms[1]]["identical_sequences"]==16
            assert checkout_receipt.check(locked,identity["source"])==old["study"]
            lab=locked.resolve()/LAB.relative_to(ROOT)
            self.plan["dev_crossover"]=dict(proof=prior["source"],commit=identity["source"],
                                             original_driver=old["overlay"]["ffn_driver.py"])
        self.files=sorted(x for x in lab.glob("ffn_*") if x.suffix in (".py",".hip",".sh"))
        assert self.files and not any((self.ref/x.name).exists() for x in self.files)
        self.plan["overlay"]={x.name:digest(x) for x in self.files}
        if a.panel:
            self.plan.update(panel=digest(a.panel/"panel.json"),reader=digest(PV/"unseen.py"))
        if a.op_proof:
            d=a.op_proof.resolve(strict=True)
            assert (d/"device.txt").read_bytes()==(a.root/"op/device.txt").read_bytes()
            r=json.loads((d/"ffn-lab.json").read_bytes())
            assert r["verified"] and r["ref"]==S296 and len(r["tests"])>=4
            for x in self.files:
                if x.name in r["contracts"]:
                    assert digest(x)==r["contracts"][x.name]
            base={k:k.removesuffix("+cross") for k in a.arms}
            if a.factorial_product:
                base["p_top8+cross"]="p_top8"
                assert r["binaries"]["p_top8"]==r["binaries"]["p_u1"]
            if "p_duet+cross" in base:
                base["p_issue+cross"]="p_issue"
                self.plan["down_issue"]=r["down_issue"]
            if "p_issue+cross" in base:
                base["p_top8+cross"]="p_top8"
                self.plan["gate_issue"]=r["gate_issue"]
            if a.solo_decode: base["s296"]="s296"
            assert set(base.values())<=set(r["arms"])
            assert set(r["contracts"])==set(self.plan["overlay"])
            assert r["reference"]==r["binaries"]["s296"]
            for name in base.values():
                if name in EXACT:
                    validate_grid(name,r)
                    assert all(x["checks"][name]["gate_bits"]==65536*768 for x in r["tests"])
                    assert all(x["timed_output_exact"] and x["checks"][name]["ok"]
                               and x["checks"][name]["exact"] for x in r["tests"])
                    current=r["binaries"]["s296"]
                    own_proof(name,{"kernels":{"pack4_kn":current["gate"]}},current,r["binaries"][name])
            self.plan["proof"]=dict(sha256=digest(d/"ffn-lab.json"),
                                    binaries={k:r["binaries"][v] for k,v in base.items()},
                                    libraries=r.get("libraries",{}))
            if any(k!=v for k,v in base.items()):
                assert sum("norm_boundary" in x for x in r["tests"])==3
                assert all(x["norm_boundary"]["exact"] for x in r["tests"] if x["site"]!=191)
                self.plan["proof"]["norm"]=r["norm"]
            if "wave_budget" in r:
                assert "p_duet+cross" in base and "encoding" in r
                from ffn_budget import lab_request
                self.plan["proof"]["wave_budget"]=lab_request(r)
            if a.budget_grid:
                from ffn_budget import allowed as check_budget
                self.plan["budget_grid"]=True
                check_budget(self.plan)
            if a.schedule_control:
                from ffn_grid_compare import control,allowed
                from issue_receipt import ledger
                other=a.schedule_control.resolve(strict=True)
                assert (other/"device.txt").read_bytes()==(d/"device.txt").read_bytes()
                for path in (d,other):
                    proof=ledger(path)
                    assert proof["task"]=="lab" and proof["source"]==self.plan["study"]["source"]
                self.plan["comparison"]=control(r,json.loads((other/"ffn-lab.json").read_bytes()),proof["evidence"])
                allowed(self.plan)
            if "encoding" in r and "down_issue" in self.plan:
                # Comparing p_issue to a new Down AND a new encoder would
                # invalidate the original isolated Down crossover.
                if a.task=="natural" and not (a.issue_serving or a.value_audit or a.dev_crossover):
                    assert a.budget_grid or (a.schedule_control and self.plan["comparison"]["changed"]!=["encode"])
                self.plan["encoding"]=r["encoding"]
        if a.decode_proof:
            d=a.decode_proof.resolve(strict=True)
            assert (d/"device.txt").read_bytes()==(a.root/"op/device.txt").read_bytes()
            r=json.loads((d/"ffn-dec-pair.json").read_bytes())
            assert r["verified"] and r["ref"]==S296 and r["count"]==508
            assert r["contracts"]==self.plan["overlay"]
            assert r["index"]==json.loads((a.op_proof/"ffn-lab.json").read_bytes())["index"]
            assert r["checks"][a.decode_pair]==[0]*12
            assert set(r["libraries"])=={"ffn_rank","ffn_tail"}
            self.plan["decode_checked"]={k:r[k] for k in ("libraries","routers","baseline","bus","index","checks")}
            self.plan["decode_checked"]["sha256"]=digest(d/"ffn-dec-pair.json")
            self.plan["proof"]["libraries"].update(r["libraries"])
            if a.packed_decode:
                from ffn_recipe import physical
                td=a.compact_proof.resolve(strict=True)
                assert (td/"device.txt").read_bytes()==(d/"device.txt").read_bytes()
                from ffn_product_link import MODES,attach
                if a.packed_decode in MODES:
                    assert physical(a.arms,a.packed_decode)==60
                    attach(self.plan,td,r,a.mirror_product)
                    if a.device_crossover:
                        from ffn_mode import attach_choice
                        attach_choice(self.plan,td)
                else:
                    path=td/"ffn-compact.json"
                    qr=json.loads(path.read_bytes())
                    k=str(a.packed_decode)
                    assert qr["verified"] and qr["ref"]==S296 and qr["sites"]==508
                    assert all(qr[x]==r[x] for x in ("contracts","index","bus","libraries"))
                    assert qr["sector_map"][k]==physical(a.arms,a.packed_decode)
                    assert qr["checks"][k]==[0]*4 and qr["chain_mismatch"][k]==0
                    self.plan["decode_checked"]["compact"]=dict(
                        sha256=digest(path),mode=a.packed_decode,layers_steps=qr["sites"],
                        checks=qr["checks"][k],chain_mismatch=qr["chain_mismatch"][k])
        if a.primary_replica:
            self.plan["primary_replica"]=replica_binding(pair,registration,self.plan)
        if a.selection_lock:
            from study_protocol import prelaunch,control_launch
            reg=json.loads(a.selection_lock.read_bytes())
            check=control_launch if a.task in ("bf16","native") else prelaunch
            self.plan["registration"]=check(self.plan,reg)
        if a.dev_crossover:
            for key in ("overlay","proof","decode_checked","ref"):
                assert self.plan[key]==old[key],key
            if a.packed_decode==164:
                for key in ("gate_issue","down_issue","encoding","runner"):
                    assert self.plan[key]==old[key],key
        if a.primary_replica or a.dev_crossover:
            # Use the newer evidence driver only after verifying the operator
            # proofs at the qualified commit. Replace no compute code.
            driver=LAB/"ffn_driver.py"
            self.files[self.files.index(lab/driver.name)]=driver
            self.plan["overlay"][driver.name]=digest(driver)
        if a.task=="lab":
            assert (a.inputs.parent/"device.txt").read_bytes()==(a.root/"op/device.txt").read_bytes()
            self.plan["index"]=digest(a.inputs/"index.json")
            if a.lab_compact_control:
                d=a.lab_compact_control.resolve(strict=True)
                assert (d/"device.txt").read_bytes()==(a.root/"op/device.txt").read_bytes()
                record=d/"ffn-compact.json"
                check=json.loads(record.read_bytes())
                earlier=json.loads((d/"ffn-plan.json").read_bytes())
                assert earlier["study"]["verified"] and earlier["ref"]["verified"]
                assert check["verified"] and check["sites"]==508
                assert check["index"]==self.plan["index"]==earlier["index"]
                assert check["ref"]==S296==earlier["ref"]["source"]
                assert check["contracts"]==earlier["overlay"] and check["study"]==earlier["study"]["source"]
                assert check["checks"]["64"]==[0]*4 and check["chain_mismatch"]["64"]==0
                assert check["sector_map"]["64"]==60
                assert set(check["libraries"])=={"ffn_rank","ffn_tail"}
                for name,h in check["libraries"].items():
                    assert digest(d/(name+".so"))==h
                    assert digest(d/(name+".hip"))==check["contracts"][name+".hip"]
                self.plan["prior_compact"]=dict(commit=check["study"],bus=check["bus"],report=digest(record),
                                                libraries=check["libraries"],gate=10,tail=64)

    def stage(self,ns,commands):
        if ns.action in ("model","stage"):
            commands[ns.action][2]="/work/ffn_driver.py"
        elif ns.action=="moe":
            commands["moe"]=["ffn-lab","custom","/work/ffn_lab.py"]
        else:
            assert ns.action in ("bf16","native")
        cmd="cp "+shlex.join([str(x) for x in self.files])+' "$out"/\n'
        if self.args.task=="lab" and "--decode" in self.args.extra:
            ref=self.args.root/"bridge-fixed"
            control=json.loads((ref/"requests.json").read_bytes())
            a=control["samples"][0]["audit"]
            assert control["complete"] and a["decode_mv"]["modes"]["gate"]==87 and a["wave_tail"]["mode"]==31
            assert (ref/"device.txt").read_bytes()==(self.args.root/"op/device.txt").read_bytes()
            libs=self.plan["decode"]={}
            for name,which in (("wave_mv","decode_mv"),("down_tail","wave_tail")):
                path=ref/(name+".so")
                assert digest(path)==a[which]["library"]
                libs[name]=digest(path)
                cmd+="cp "+shlex.quote(str(path.resolve()))+' "$out"/\n'
            if self.args.lab_compact_control:
                for name,h in self.plan["prior_compact"]["libraries"].items():
                    path=self.args.lab_compact_control.resolve()/(name+".so")
                    assert digest(path)==h
                    cmd+="cp "+shlex.quote(str(path))+' "$out"/prior_'+name+'.so\n'
        if self.args.mirror_product:
            for name,h in self.plan["mirror_product"]["libraries"].items():
                f=self.args.compact_proof/("prior_"+name+".so")
                assert digest(f)==h
                cmd+="cp "+shlex.quote(str(f.resolve()))+' "$out"/\n'
        if self.args.op_proof:
            if "gate_issue" in self.plan:
                from ffn_issue_live import IMAGE
                gate_file=self.args.op_proof/IMAGE
                assert digest(gate_file)==self.plan["gate_issue"]["after"]
                cmd+="cp "+shlex.quote(str(gate_file.resolve()))+' "$out"/\n'
            if "down_issue" in self.plan:
                from ffn_duet_live import IMAGE as DOWN_IMAGE
                down_file=self.args.op_proof/DOWN_IMAGE
                assert digest(down_file)==self.plan["down_issue"]["after"]
                cmd+="cp "+shlex.quote(str(down_file.resolve()))+' "$out"/\n'
            if self.args.schedule_control:
                cmd+='mkdir "$out/comparison"\n'
                for key,image in (("gate",IMAGE),("down",DOWN_IMAGE)):
                    obj=self.args.schedule_control/image
                    assert digest(obj)==self.plan["comparison"][key+"_issue"]["after"]
                    cmd+="cp "+shlex.quote(str(obj.resolve()))+' "$out/comparison"/\n'
            for name,want in self.plan["proof"]["libraries"].items():
                assert name.startswith("ffn_") and name.isidentifier()
                link=self.args.op_proof/(name+".so")
                if name in ("ffn_rank","ffn_tail") and self.args.decode_proof:
                    link=self.args.decode_proof/(name+".so")
                if name in ("ffn_product","ffn_modegate","ffn_modetail"):
                    link=self.args.compact_proof/(name+".so")
                assert digest(link)==want
                cmd+="cp "+shlex.quote(str(link.resolve()))+' "$out"/\n'
        if ns.panel:
            cmd+="cp "+shlex.quote(str(PV/"unseen.py"))+' "$out"/\n'
        return cmd+"printf '%s\\n' "+shlex.quote(json.dumps(self.plan))+' > "$out/ffn-plan.json"\n'


def main():
    if not __debug__: raise RuntimeError("Assertions must be enabled")
    a=parse()
    cmd=command(a)
    if a.plan:
        print(shlex.join(cmd))
        return
    study=Study(a)
    sys.argv=[str(PV/"runner.py"),*cmd]
    from device_stats import sample
    with sample(a.gpu,a.out,a.telemetry):
        runner.launch(HERE=study.ref,study=study)


if __name__=="__main__":
    main()
