"""Export a checked, shareable snapshot of a next_run panel qualification.

Consumes the private tree, never copies prompts, traces, activations or
libraries. Run on the host after "prepare fixed". Use an empty destination.
Any missing or inconsistent proof is fatal. No evaluation split is opened.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

import next_check
from prefill_rules import validated

SAFE_OPTIONS = ("tensor_parallel_size","enable_prefix_caching","max_num_batched_tokens",
                "max_num_seqs","max_model_len","dtype","enforce_eager","worker_cls")


def read(path):
    return json.loads(path.read_bytes())


def compact(source):
    x=read(source)
    x["options"]={k:x["options"][k] for k in SAFE_OPTIONS}
    x["source_report_sha256"]=next_check.sha(source)
    return x


def identity(folder):
    board=(folder/"device.txt").read_text().split()[0]
    source=(folder/"commit.txt").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]",board):
        raise ValueError("Invalid device stamp")
    if not re.fullmatch(r"[0-9a-f]{40}",source):
        raise ValueError("Invalid Git stamp")
    return board,source


def publish(path,base,files,**notes):
    board,source=identity(base)
    path.mkdir()
    digests={}
    for key,item in files.items():
        raw=(item.read_bytes() if isinstance(item,Path) else
             (json.dumps(item,allow_nan=False,separators=(",",":"))+"\n").encode())
        body=str(json.loads(raw)).lower()
        if any(token in body for token in ("@","/root","/home/","/dev/","/cases/","/mnt/",
                "/work/","/tmp/","/models/","/data/","/app/","ssh ","password","access_token",
                "prompt_token_ids","output_token_ids","github_pat_","ghp_")):
            raise ValueError(f"Unexpected private field in {key}")
        name=key+".json"
        (path/name).write_bytes(raw)
        digests[name]=hashlib.sha256(raw).hexdigest()
    stamp=dict(board=board,source=source,files=digests,notes=notes)
    (path/"manifest.json").write_text(json.dumps(stamp,indent=2)+"\n")


def bridge_receipt(parent,subset,scan,expected,proof,solo):
    from bridge_check import bound,tail_checked
    assert identity(scan)==expected
    edits=read(scan/"epilogue-plan.json")
    assert edits and len(set(edits))==len(edits) and edits==read(subset/"epilogue-plan.json")
    proof.update(pageproof=scan/"page-audit.json",mvproof=scan/"mv-audit.json")
    mv=read(proof["mvproof"])
    if "tail" in edits:
        folder=parent/"tail-probe"
        assert identity(folder)==expected
        tip=folder/"wave-tail.json"
        for log in (scan,subset):
            assert next_check.sha(log/"tail-proof.json")==next_check.sha(tip)
            assert next_check.sha(log/"down_tail.so")==read(tip)["library"]
        tail_checked(read(tip),read(parent/"tail.json"),mv)
        proof.update(wave_tail=tip,tail_isa=parent/"tail.json")
    bound(solo,mv,bus=int(expected[0].split(":")[1],16),
          binary=solo["binary"],plan=solo["refinement"],expected=edits)
    return set(edits)


def natural_receipts(root,out,names,common,expected,solo,include,*,sealed=False):
    """Publish paired natural-generation runs without text or model paths."""
    from next_stage import extract,comparison
    extras=("fp-panel","fp-sites","p127-sites","guard-candidate")
    if "decode-pairs" in include:
        if (("hidden-qkv" in include)==("bridge" in include) or
                any(s in include for s in ("natural","holdout","rank-pairs","bridge-natural",*extras))):
            raise ValueError("Compare one shortcut against the frozen and base candidates")
    if "bridge-natural" in include and not {"bridge","natural"}<=set(include):
        raise ValueError("A timed shortcut needs both its fixed proof and natural baselines")
    if not {"natural","rank-pairs","decode-pairs",*extras}.intersection(include):
        return
    if ("rank-pairs" in include and "rank-control" not in include) or (
        set(extras).intersection(include) and "natural" not in include
    ) or (("fp-sites" in include)!=("p127-sites" in include)):
        raise ValueError("Supply natural for site controls, rank-control for rank-pairs")
    actions=["bf16","native","frozen"] if "natural" in include else []
    actions += ["v1119",*(s for s in extras if s in include)]
    if "rank-pairs" in include:
        actions.append("split")
    actions.append("candidate")
    if "bridge-natural" in include or "decode-pairs" in include:
        actions.append("hidden-natural" if "hidden-qkv" in include else "bridge-natural")
    tag=names["attention"]+("holdout" if sealed else "")
    suite=tag+"suite"
    arms={}
    for step in actions:
        sub=root/step
        key=step.replace("-","_")
        assert identity(sub)==expected
        result=extract(sub/"requests.json")
        cfg=result["config"]
        assert len(result["rows"])==384
        arms[key]=result
        if step in ("bf16","native","frozen"):
            assert cfg["arm"]==step
            continue
        assert cfg["arm"]=="pv" and cfg["binary"]==solo["binary"] and cfg["stage"]==solo["stage"]
        assert next_check.sha(sub/"proof.json")==next_check.sha(common["both"])
        if step=="v1119":
            assert cfg["variant"]==1119 and not cfg.get("dataflow") and not cfg.get("refinement")
            continue
        proof=dict(common)
        if step=="hidden-natural":
            shadow=root/"hidden-shadow"
            assert identity(shadow)==expected
            proof.update(pageproof=shadow/"page-audit.json",mvproof=shadow/"mv-audit.json")
            assert cfg["hidden_qkv"]==read(root/"hidden-fixed"/"requests.json")["hidden_qkv"]
        if step=="bridge-natural":
            parent=root.parent if sealed else root
            bridge_receipt(parent,sub,parent/"bridge-shadow",expected,proof,cfg)
        if step=="split":
            shadow=root/"control-shadow"
            assert identity(shadow)==expected
            proof.update(pageproof=shadow/"page-audit.json", mvproof=shadow/"mv-audit.json")
            assert cfg["decode_mv"]["modes"]["gate"]==53 and cfg["refinement"]==solo["refinement"]
        if step=="fp-panel":
            shadow=root/"fp-shadow"
            assert identity(shadow)==expected
            proof.update(pageproof=shadow/"page-audit.json",mvproof=shadow/"mv-audit.json")
            assert cfg["variant"]==1232 and not cfg.get("refinement")
        for origin,copy in (("routing","route-proof.json"),("moe","moe-proof.json"),
                            ("pageproof","page-checked.json"),("mvproof","mv-checked.json")):
            assert next_check.sha(sub/copy)==next_check.sha(proof[origin])
        publish(out/(tag+"nat_"+key),sub,dict(**proof,joint=sub/"joint.json"),**names,
                label=key,natural=suite,natural_source=expected[1])
    main=arms["candidate"]["config"]
    assert main["refinement"]==solo["refinement"] and main["dataflow"]==solo["dataflow"]
    from prefill_rules import validated
    base=validated(main["refinement"])
    if "split" in arms:
        assert main["decode_mv"]["modes"]["gate"] in (81,85,86,87)
        alternate=arms["split"]["config"]
        assert all(main[k]==alternate[k] for k in ("binary","refinement","dataflow","producer","decode_pages","expert_next","mixer"))
        assert main["decode_mv"]["library"]==alternate["decode_mv"]["library"]
    for arm,which in (("fp_sites",1232),("p127_sites",1233)):
        if arm not in arms:
            continue
        other=arms[arm]["config"]
        assert other["dataflow"]==main["dataflow"]
        assert validated(other["refinement"])=={k:(which if v in (1229,1246) else v) for k,v in base.items()}
    if "bridge_natural" in arms or "hidden_natural" in arms:
        alternative=arms["bridge_natural" if "bridge_natural" in arms else "hidden_natural"]["config"]
        from o_contract import matched
        matched(main["producer"],alternative["producer"])
        assert all(alternative[k]==main[k] for k in
                   ("binary","stage","dataflow","refinement","expert_next",
                    "decode_pages","decode_mv","decode_route"))
        assert "mix_norm" not in main and "mix_reference" not in main
        merged="mix_reference" in alternative
        assert alternative["mixer"]==dict(main["mixer"],calls=4 if merged else 192)
        if merged:
            from system_study import mix_stamp
            mix_stamp(alternative,alternative)
            base=root.parent if sealed else root
            assert alternative["mix_reference"]==read(base/"bridge-fixed"/"requests.json")["mix_reference"]
        for k in ("norm_router","wave_tail","hidden_qkv"):
            assert k not in main
    if "guard_candidate" in arms:
        alternate=arms["guard_candidate"]["config"]
        assert all(main[k]==alternate[k] for k in
                   ("binary","stage","dataflow","producer","expert_next","mixer"))
        alt=validated(alternate["refinement"])
        delta={key:(v,alt[key]) for key,v in base.items() if v!=alt[key]}
        assert delta=={(24576,43):(1246,1215),(32768,43):(1246,1215)}
    for name in ("candidate","fp_sites","p127_sites","fp_panel","guard_candidate"):
        if name in arms:
            check=arms[name]["config"]
            for field in ("decode_mv","decode_pages","decode_route"):
                assert check[field]==main[field]
    publish(out/suite,root/"candidate",dict(**arms,summary=comparison(arms)),order=list(arms))


def fixed_receipt(root,fixed,shadow,expected,include):
    assert identity(fixed)==identity(shadow)==expected
    op=root/"op"/"op.json"
    solo=compact(fixed/"requests.json")
    evidence=read(op)
    assert solo["binary"]==evidence["binary"] and solo["stage"]==evidence["stage"]
    for log in (fixed,shadow):
        assert next_check.sha(log/"proof.json")==next_check.sha(op)
        assert next_check.sha(log/"moe-proof.json")==next_check.sha(root/"moe"/"moe.json")
        assert next_check.sha(log/"route-proof.json")==next_check.sha(root/"route"/"route-audit.json")
        assert next_check.sha(log/"page-op.json")==next_check.sha(root/"pages"/"page.json")
        assert next_check.sha(log/"mv-op.json")==next_check.sha(root/"dot"/"mv.json")
    assert next_check.sha(fixed/"page-checked.json")==next_check.sha(shadow/"page-audit.json")
    assert next_check.sha(fixed/"mv-checked.json")==next_check.sha(shadow/"mv-audit.json")
    assert solo["refinement"]["format"]==2
    validated(solo["refinement"],evidence)
    for sample in solo["samples"]+solo["warmup"]:
        a=sample["audit"]
        assert a["pv"]["refinement"]==solo["refinement"]
        assert a["pv"]["effective"]==solo["refinement"]["counts"]
        assert not a["decode_mv"]["shadow"] and not a["decode_pages"]["shadow"]
    for key in ("mv","page"):
        proof=read(shadow/(key+"-audit.json"))
        assert proof["dataflow"]==solo["dataflow"] and proof["verified"]
    prof=read(fixed/"profiled.json")
    assert prof["median"]==solo["median"] and prof["binary"]==solo["binary"]
    from graph_spans import analyze, get_trace
    events=get_trace(fixed/"solo.trace.json")
    spans=analyze(events)
    more={}
    if "activity" in include:
        from activity_report import summarize
        audit=prof["profiled"]["audit"]
        assert audit["graph_replays"]==127 and audit["pv"]["calls"]==192
        assert audit["pv"]["refinement"]==solo["refinement"]
        more["activity"]=summarize(events,audit["pv"])
        from system_study import mix_stamp
        mix_stamp(solo,audit)
        for step in more["activity"]["chunks"]:
            assert step["calls"].get("cross_norm",0)==(47 if "mix_reference" in solo else 0)
    del events
    return solo,spans,more


def export(root,dest,tag,include=()):
    if not __debug__:
        raise RuntimeError("Do not disable correctness checks")
    if not re.fullmatch("[a-z][a-z0-9_-]{0,48}",tag):
        raise ValueError("Use a short, portable, lowercase label")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    fixed=root/"fixed"
    shadow=root/"mvshadow"
    expected=identity(fixed)
    for stage in ("pages","op","route","moe","dot","mvshadow"):
        if identity(root/stage)!=expected:
            raise ValueError("All stages must share the physical device and source revision")
    op=root/"op"/"op.json"
    evidence=read(op)
    solo,spans,more=fixed_receipt(root,fixed,shadow,expected,include)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out=Path(tmp)
        names=dict(mv=tag+"mv",pages=tag+"pages",attention=tag,expert=tag)
        publish(out/names["mv"],root/"dot",dict(
            mv=root/"dot"/"mv.json",isa=root/"mvbuild.json"))
        publish(out/names["pages"],root/"pages",dict(
            pages=root/"pages"/"page.json",isa=root/"pbuild.json"))
        common=dict(both=op,linked=root/"build.json",moe=root/"moe"/"moe.json",
                    routing=root/"route"/"route-audit.json",pageproof=shadow/"page-audit.json",
                    mvproof=shadow/"mv-audit.json")
        publish(out/tag,fixed,common,**names)
        publish(out/(tag+"fixed"),fixed,dict(**common,spans=spans,solo=solo,
                                             joint=fixed/"joint.json",**more),**names)
        if "norm-shadow" in include:
            diag=root/"norm-shadow"
            assert identity(diag)==expected
            comparison=read(diag/"norm-live.json")
            assert comparison["checked"] and comparison["sites"]==solo["refinement"]
            assert comparison["attention"]==solo["binary"] and comparison["dataflow"]==solo["dataflow"]
            assert next_check.sha(diag/"proof.json")==next_check.sha(op)
            publish(out/(tag+"norm"),diag,dict(norm_live=comparison),**names)
        if "bridge" in include:
            ctrl,scan=root/"bridge-fixed",root/"bridge-shadow"
            other,nodes,detail=fixed_receipt(root,ctrl,scan,expected,include)
            assert all(other[k]==solo[k] for k in ("refinement","dataflow","stage","binary"))
            edits=set(read(ctrl/"epilogue-plan.json"))
            assert edits and edits==set(read(scan/"epilogue-plan.json"))
            assert edits<={"router","hidden","tail"}
            from o_contract import matched
            ref=solo["samples"][0]["audit"]["producer"]
            alt=other["samples"][0]["audit"]["producer"]
            matched(ref,alt)
            direct="direct_mode" in alt.get("out_rows",{})
            assert direct==(ctrl/"o-direct-plan").is_file()==(scan/"o-direct-plan").is_file()
            saved=48*len(edits)-int("hidden" in edits)+48*direct
            assert nodes["nodes"]+saved==spans["nodes"] and nodes["layout"]!=spans["layout"]
            proof=dict(common)
            assert edits==bridge_receipt(root,ctrl,scan,expected,proof,other)
            for key in ("norm_router","hidden_qkv","wave_tail"):
                assert all(key not in x["audit"] for x in solo["samples"]+solo["warmup"])
            publish(out/(tag+"bridge"),ctrl,dict(**proof,spans=nodes,solo=other,
                    joint=ctrl/"joint.json",**detail),baseline=tag+"fixed",epilogues=sorted(edits),**names)
        if "hidden-qkv" in include:
            ctrl,scan=root/"hidden-fixed",root/"hidden-shadow"
            other,nodes,detail=fixed_receipt(root,ctrl,scan,expected,include)
            assert all(other[k]==solo[k] for k in ("refinement","dataflow","stage","binary"))
            assert nodes["nodes"]+47==spans["nodes"]
            assert nodes["layout"]!=spans["layout"]
            assert all("hidden_qkv" not in x["audit"] for x in solo["samples"]+solo["warmup"])
            proof=dict(common,pageproof=scan/"page-audit.json",mvproof=scan/"mv-audit.json")
            publish(out/(tag+"hidden"),ctrl,dict(**proof,spans=nodes,solo=other,
                    joint=ctrl/"joint.json",**detail),baseline=tag+"fixed",**names)
        if "rank-control" in include:
            ctrl,scan=root/"control-fixed",root/"control-shadow"
            split,nodes,detail=fixed_receipt(root,ctrl,scan,expected,include)
            assert split["refinement"]==solo["refinement"] and split["dataflow"]==solo["dataflow"]
            fast=solo["samples"][0]["audit"]["decode_mv"]
            stock=split["samples"][0]["audit"]["decode_mv"]
            assert stock["modes"]["gate"]==53 and fast["modes"]["gate"] in (81,85,86,87)
            assert stock["library"]==fast["library"]
            assert nodes["nodes"]-spans["nodes"]==48
            common_split=dict(common,pageproof=scan/"page-audit.json",mvproof=scan/"mv-audit.json")
            publish(out/(tag+"control"),ctrl,dict(**common_split,spans=nodes,solo=split,
                    joint=ctrl/"joint.json",**detail),**names)
        if "guard-candidate" in include:
            ctrl=root/"guard-fixed"
            other,nodes,detail=fixed_receipt(root,ctrl,shadow,expected,include)
            assert other["dataflow"]==solo["dataflow"] and other["binary"]==solo["binary"]
            a=validated(solo["refinement"])
            b=validated(other["refinement"])
            assert {k:(v,b[k]) for k,v in a.items() if v!=b[k]}=={
                (24576,43):(1246,1215),(32768,43):(1246,1215)}
            assert nodes["nodes"]==spans["nodes"]
            publish(out/(tag+"guard"),ctrl,dict(**common,spans=nodes,solo=other,
                    joint=ctrl/"joint.json",**detail),**names)
        for part in ("down", "mix"):
            key = part + "-cross"
            if key not in include:
                continue
            sub=root/key
            assert identity(sub)==expected
            crossed=read(sub/(key+".json"))
            assert ("mix_proof" in crossed) == (part == "mix")
            assert crossed["complete"] and crossed["policy"]==solo["refinement"]
            assert crossed["flows"][1]==solo["dataflow"]
            for src,dst in (("both","proof.json"),("moe","moe-proof.json"),("routing","route-proof.json"),
                            ("pageproof","page-checked.json"),("mvproof","mv-checked.json")):
                assert next_check.sha(sub/dst)==next_check.sha(common[src])
            publish(out/(tag+part),sub,dict(**common,joint=sub/"joint.json",
                    **{part+"_cross": sub/(key+".json")}),**names)
        if "qkv-cross" in include:
            sub=root/"qkv-cross"
            assert identity(sub)==expected
            crossed=read(sub/"qkv-cross.json")
            assert crossed["complete"] and crossed["policy"]==solo["refinement"]
            publish(out/(tag+"qkv"),sub,dict(both=op,linked=root/"build.json",
                   joint=sub/"joint.json",qkv_control=sub/"qkv-baseline.json",
                   qkv_cross=sub/"qkv-cross.json"))
        if "flow" in include:
            from flow_repeat import ARMS
            winner=solo["samples"][0]["audit"]
            assert winner["decode_pages"]["choice"]=="flip8" and "out_rows" in winner["producer"]
            for label,(page,correct) in ARMS.items():
                parent=root/("flow-"+label)
                ctrl,scan=parent/"fixed",parent/"mvshadow"
                other,nodes,detail=fixed_receipt(root,ctrl,scan,expected,include)
                assert other["refinement"]==solo["refinement"] and other["dataflow"]==solo["dataflow"]
                x=other["samples"][0]["audit"]
                assert x["decode_pages"]["choice"]==page
                for key in ("decode_route","decode_mv"):
                    assert x[key]==winner[key]
                assert x["producer"]["binary"]==winner["producer"]["binary"]
                assert bool("out_rows" in x["producer"])==correct
                if correct:
                    assert x["producer"]["out_rows"]==winner["producer"]["out_rows"]
                assert x["decode_pages"]["library"]==winner["decode_pages"]["library"]
                assert nodes["nodes"]==spans["nodes"]
                evidence_arm=dict(common,pageproof=scan/"page-audit.json",mvproof=scan/"mv-audit.json")
                publish(out/(tag+label),ctrl,dict(**evidence_arm,spans=nodes,solo=other,
                        joint=ctrl/"joint.json",**detail),**names)
        for action in ("panel-cross","pv-cross"):
            if action not in include:
                continue
            sub=root/action
            assert identity(sub)==expected
            graph=read(sub/"panel-cross.json")
            assert graph["complete"] and bool(graph.get("matched"))==(action=="pv-cross")
            assert graph["policy"]==solo["refinement"]
            publish(out/(tag+("cross" if action=="panel-cross" else "pv")),sub,
                    dict(**common,joint=sub/"joint.json",panel_cross=sub/"panel-cross.json"),**names)
        def snapshot_identity(frozen):
            if any(k in frozen["audit"] for k in ("norm_router","hidden_qkv","wave_tail")):
                assert "bridge" in include
                ref=read(root/"bridge-fixed"/"requests.json")
                next_check.same_graph_capture(frozen,ref)
                return dict(fused_reference=tag+"bridge")
            assert frozen["audit"]["decode_mv"]==solo["samples"][0]["audit"]["decode_mv"]
            return {}
        if "live" in include:
            assert identity(root/"live")==expected==identity(root/"live-check")
            snap=root/"snapshot"/"live.json"
            frozen=read(snap)
            assert frozen["audit"]["pv"]["refinement"]==solo["refinement"]
            context=snapshot_identity(frozen)
            publish(out/(tag+"live"),root/"live-check",dict(
                live=snap,joint=root/"live"/"joint.json",checked=root/"live-check"/"livecheck.json"),
                proofs=tag,**context)
        if "cohort" in include:
            sub=root/"cohort"
            checks=root/"cohort-check"
            assert identity(sub)==expected==identity(checks)
            group=root/"cohort-snapshots"
            paths=sorted(group.glob("case-*/live.json"))
            assert paths and len(paths)==len(list(checks.glob("livecheck-*.json")))
            seen=set()
            for path in paths:
                frozen=read(path)
                case=frozen["case"]
                assert 0<=case<64 and path.parent.name==f"case-{case}" and frozen["shard"]==0
                assert frozen["prompt_digest"] not in seen
                seen.add(frozen["prompt_digest"])
                assert frozen["audit"]["pv"]["refinement"]==solo["refinement"]
                context=snapshot_identity(frozen)
                assert next_check.sha(path)==next_check.sha(sub/f"snapshot-{case}.json")
                publish(out/(tag+f"case{case}"),checks,dict(live=path,joint=sub/"joint.json",
                        checked=checks/f"livecheck-{case}.json"),proofs=tag,**context)
        natural_receipts(root,out,names,common,expected,solo,include)
        if "holdout" in include:
            if "natural" not in include:
                raise ValueError("Export the original panel together with the sealed one")
            sealed=["natural"]
            if "bridge-natural" in include:
                sealed+=["bridge","bridge-natural"]
            natural_receipts(root/"holdout",out,names,common,expected,solo,sealed,sealed=True)
            from qualification import verify_pair
            verify_pair(out/(tag+"suite"),out/(tag+"holdoutsuite"),
                        series=2 if "bridge-natural" in include else 1)
        for folder in sorted(out.iterdir()):
            next_check.check(folder)
        dest.mkdir()
        for folder in sorted(out.iterdir()):
            shutil.move(str(folder),dest/folder.name)
    print("verified",expected,solo["dataflow"],solo["median"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--tag",default="panel")
    parser.add_argument("--include",nargs="+",choices=("activity","live","panel-cross","pv-cross","rank-control",
                        "natural","fp-panel","fp-sites","p127-sites","cohort","flow","qkv-cross","down-cross","mix-cross","rank-pairs","guard-candidate","holdout","norm-shadow","hidden-qkv","bridge","bridge-natural","decode-pairs"),
                        default=[],help="Fail if any requested evidence is missing or from a different experiment")
    a=parser.parse_args()
    export(a.root,a.dest,a.tag,a.include)
