"""Recompute a four-engine handoff from a private scratch or the text-only export."""
import argparse
from datetime import datetime
import json
import re
from pathlib import Path

import numpy as np

from alerts85 import write_new
from audit import read
from native85 import LOCK, OPTIONS
from operator56 import compare
from proof_chain import audit, sha
from review44 import as_json, builds, same
from stage35 import analyze

HERE=Path(__file__).resolve().parent
BUNDLE=HERE/"evidence"/"handoff85"
REVERSE=HERE/"evidence"/"handoff86"
ARMS={"bf16":"bf16","frozen":"frozen","matched":"fp16-pv","candidate":"standalone"}


def load(path):
    return json.loads(path.read_bytes())


def instance(base,name,board):
    """Inspect metadata from the running container, never the raw process environment."""
    meta=load(base/("instance-"+name+".json"))
    assert name in (*ARMS.values(),"escape","smoke","alerts-rest","compat-quality")
    # Refuse extra inspection fields, including environment or host paths.
    assert set(meta)=={"role","board","pci_bus","container","started","image","network","auto_remove","readonly"}
    assert meta["role"]==name and meta["board"]==board and meta["image"]==load(LOCK)["image"]["id"]
    assert meta["auto_remove"] is True and meta["network"]=="none" and re.fullmatch("[0-7]",board)
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,9})?Z",meta["started"])
    datetime.fromisoformat(meta["started"][:19])
    assert re.fullmatch(r"[0-9a-f]{64}",meta["container"])
    assert re.fullmatch(r"[0-9a-f]{8}:[0-9a-f]{2}:[0-9a-f]{2}[.][0-7]",meta["pci_bus"])
    expected={"/models","/tasks","/flagos-src"}
    if name!="bf16":
        expected.add("/flagtree")
    if name in ("standalone","escape","fp16-pv","alerts-rest","smoke"):
        expected.update(("/guard-h.so","/guard-t.so","/guard-proof.json","/ingress.so","/ingress-proof.json"))
    if name in ("standalone","alerts-rest","smoke"):
        expected.update(("/pv-proof.json","/pv-tail.so","/tested-history.so"))
    if name=="smoke":
        expected.update("/previous-"+lib for lib in ("guard-h.so","guard-proof.json","guard-t.so",
                                                        "pv-proof.json","pv-tail.so","tested-history.so"))
    if name=="compat-quality":
        expected.add("/flagos-src/backends/mthreads_s5000/vendor_int8_runtime.py")
    assert meta["readonly"]==sorted(expected)
    return meta


def interrupted_attempt(base=BUNDLE):
    """The failed frozen attempt was halted. No rows may be spliced into the replay."""
    fault=load(base/"interrupted.json")
    recovery=load(base/"recovery.json")
    retry=instance(base,"frozen",fault["metadata"]["board"])
    old=fault["metadata"]
    assert all(old[k]==retry[k] for k in ("role","board","image","pci_bus","readonly"))
    assert not fault["pv_loaded"] and not {"pv","ingress","previous"} & fault["dispatch"].keys()
    assert fault["dispatch"]["quant_methods"]["SharedW8A8Int8MoEMethod"]==48
    assert fault["inactive_s"]>300 and fault["completed"]==fault["last_index"]+1==172
    assert fault["expected"]==384 and fault["all_frozen"] and fault["graphs_per_completed"]==127
    assert fault["last_id"]==(HERE/"request_ids.txt").read_text().splitlines()[171]
    assert fault["measurement_rows_included"]==recovery["stalled_rows_accepted"]==0
    assert fault["partial_log_sha256"]==recovery["initial_log_sha256"]
    assert old["container"]==recovery["excluded_container"]!=retry["container"]
    assert retry["container"]==recovery["replay_container"] and retry["started"]==recovery["replay_started"]
    assert recovery["exit_after_stop"]==137 and recovery["pci_bus"]==retry["pci_bus"]
    assert recovery["matmul"]==dict(size=[256]*3,input_ones=True,precision="float16",
                                   output_all_equal=256,synchronized=True)
    assert old["started"]<fault["utc"]<retry["started"]
    return fault


def exclusions(base=BUNDLE):
    first=interrupted_attempt(base)
    second=load(base/"interrupted-again.json")
    report=load(base/"exclusions.json")
    assert second["metadata"]==load(base/"instance-frozen.json")
    assert len(report["attempts"])==2
    ids=(HERE/"request_ids.txt").read_text().splitlines()
    for count,fault,entry in zip((172,293),(first,second),report["attempts"],strict=True):
        assert fault["completed"]==entry["completed"]==count==fault["last_index"]+1
        assert entry["file"]==fault["partial_log_sha256"] and entry["container"]==fault["metadata"]["container"]
        assert entry["accepted"]==fault["measurement_rows_included"]==0 and entry["stop_exit"]==137
        assert fault["last_id"]==ids[count-1] and fault["inactive_s"]>300
        assert not fault["pv_loaded"] and fault["all_frozen"] and fault["expected"]==384
        assert "pv" not in fault["dispatch"] and fault["dispatch"]["quant_methods"]["SharedW8A8Int8MoEMethod"]==48
    assert report["driver_xid"]==1000003 and report["mmu_page_fault"]
    assert report["pci"]==second["metadata"]["pci_bus"][-12:]
    epoch=int(datetime.fromisoformat(report["second_fault_time"]).timestamp())
    assert int(datetime.fromisoformat(second["last_write"]).timestamp())==epoch
    messages=second["trimmed_driver_messages"]
    assert len(messages)==report["repeats_same_second"]==4
    assert all("XID=1000003-gpu_memory_page_fault" in line and f"TS={epoch}" in line for line in messages)
    return report


def verify_live_export(base=BUNDLE):
    # Anchor this acceptance run to its original rebuild. Other developers'
    # runs should use summarize(), without the recorded card and container IDs.
    source=load(base/"rebuild.json")
    previous=HERE/"evidence"/"rebuild44.json"
    reverse=base.resolve()==REVERSE
    if reverse:
        assert source["commit"]=="f9b999f800e26fd05983a7e0faae390ba224898c"
        assert source["manifest_sha256"]=="b9eb70327697bcd1446489bf67dd572ab21c1ea82fbddba452d6a681e50e80a4"
        assert source["extracted_files_checked"]==1866
        assert sha(base/"input-check.json")==sha(BUNDLE/"input-check.json")
        assert sha(base/"ir.json")==sha(BUNDLE/"ir.json")
        for name in ("raw","post","fp"):
            file=f"reference-{name}.json"
            assert load(base/file)["output_sha256"]==load(BUNDLE/file)["output_sha256"]
    else:
        assert source["commit"]=="aa730e60d90cca34dded5d0fec8b58da77aeb2bd"
        assert source["archive_sha256"]=="7646da2f3fbcf4cb4c3a08b7a9ac395ae0a287c0149d02a3508e25b265f03d64"
        assert source["extracted_files_checked"]==1822
    assert source["original"]==sha(previous)
    assert source["raw_input_pack"]==sha(base/"input-check.json")
    assert len(source["rebuilt"])==15
    assert source["rebuilt"]=={k:v["run"] for k,v in load(previous).items()}
    op=load(base/"op.json")
    assert set(builds(op["proof"])+builds(op["guard"])+[op["measurements"][0]["writer_sha256"]])<=set(source["rebuilt"].values())
    if not reverse:
        roll=audit(base/"op.json",[base/"escape85.jsonl.gz"],base/"ir.json")
        assert roll["n"]==2 and roll["modes"]==["matched"] and roll["identity"]["fp8"]==[]
        same(roll,load(base/"escape85-verified.json"))
    short=audit(base/"op.json",[base/f"smoke{s}.jsonl.gz" for s in ("","-previous","-matched")],
                base/"ir.json")
    assert short["n"]==6 and short["modes"]==["candidate","previous","matched"]
    assert sorted(short["orders"].values())==[1]*6
    same(as_json(short),load(base/"verified-smoke.json"))
    order=("bf16","standalone","frozen","fp16-pv")
    sequence=("smoke",*reversed(order)) if reverse else ("escape","smoke","bf16","standalone")
    runs=[instance(base,k,op["gpu"]) for k in sequence]
    assert len({r["pci_bus"] for r in runs})==1 and len({r["container"] for r in runs})==len(runs)
    starts=[datetime.fromisoformat(re.sub(r"([.]\d{6})\d*Z$",r"\1+00:00",r["started"])) for r in runs]
    assert starts==sorted(set(starts))
    if not reverse:
        instance(base,"alerts-rest",load(HERE/"evidence"/"replica44-op.json")["gpu"])
        failed=exclusions(base)
        assert all(a["container"] not in {r["container"] for r in runs} for a in failed["attempts"])
        assert runs[-1]["started"] < load(base/"interrupted.json")["metadata"]["started"]
    return runs


def vendor_checks():
    """Verify the two immutable manifest IDs and distinguish driver from runtime failures."""
    from native85 import REJECT
    from published85 import DIGEST, IMAGE_ID, DRIVER_DIGEST, MISSING
    data=HERE/"evidence"
    stock=load(data/"native85.json")
    assert stock["status"]=="rejected-at-config" and stock["exit"]!=0 and stock["completed_requests"]==0
    assert stock["error"]==REJECT and stock["probe_sha256"]==sha(HERE/"native85.py")
    assert stock["checkpoint"]==load(LOCK)["checkpoints"]["int8"]
    assert stock["image"]==load(LOCK)["image"]
    assert stock["requested"]==OPTIONS
    direct,extra=[load(data/name) for name in ("published85.json","driver85.json")]
    for receipt in (direct,extra):
        assert receipt["image"]==dict(stock["image"],digest=DIGEST,id=IMAGE_ID)
        assert receipt["pinned"]==stock["image"] and receipt["checkpoint"]==stock["checkpoint"]
        assert receipt["probe_sha256"]==stock["probe_sha256"]
        assert receipt["wrapper_sha256"]==sha(HERE/"published85.py")
        assert receipt["files"]["pinned"]==receipt["files"]["alternate"]
        assert set(receipt["files"]["pinned"])=={"vllm.py","compressed_tensors.py",
            "compressed_tensors_w8a8_int8.py","libmublas.so.1"}
        assert receipt["requested"]==OPTIONS and receipt["exit"]!=0
        assert receipt["completed_requests"]==0 and "quality" not in receipt
    assert all(direct[k]==extra[k] for k in ("bus","board","created","files"))
    assert not direct["diagnostic"] and direct["extra_userspace_lib"] is None
    assert direct["status"]=="blocked-at-import" and direct["error"]==MISSING
    assert extra["diagnostic"] and extra["extra_userspace_lib"]==DRIVER_DIGEST
    assert extra["status"]=="rejected-at-config" and extra["error"]==REJECT
    return {k:sha(data/(k+".json")) for k in ("native85","published85","driver85")}


def diagnostics(base=BUNDLE):
    """Recompute the supplementary comparisons, never include them in speed."""
    from alert_check85 import verify
    from quality85 import analyze as paired_quality
    from layer_audit import records
    data=HERE/"evidence"
    receipts=vendor_checks()
    operator_file, ir=data/"replica44-op.json",data/"replica44-ir.json"
    op=load(operator_file)
    paths=[]
    alarms=[]
    actual=[]
    for suffix in ("control","first","rest"):
        name="alerts-"+suffix
        path=data/("guard85-"+name+".jsonl.gz")
        check=verify(path,op,load(ir),name)
        same(as_json(check),load(data/("guard85-verified-"+name+".json")))
        if suffix!="control":
            paths.append(path)
            alarms.extend(check["alerts"])
            actual.extend(r for r in read(path)[1] if r["index"]==212)
    whole=as_json(audit(operator_file,paths,ir,True))
    server_check=load(data/"guard85-verified-alerts.json")
    server_check["logs"]={"guard85-"+k:v for k,v in server_check["logs"].items()}
    same(whole,server_check)
    assert whole["n"]==384 and whole["summary"]["all"]["n"]==384*192
    assert len(actual)==1
    drift={str(item["context"]):item["l2"] for item in records(actual) if item["layer"]==16}
    db=load(data/"cross44-summary.json")
    # Compare the compatible engine only to the locked task set on its own board.
    baseline={k:data/db["metadata"][k]["file"] for k in ("bf16","frozen","candidate")}
    for k,path in baseline.items():
        assert db["metadata"][k]["sha256"]==sha(path)
    q=paired_quality(data/"compat85.jsonl.gz",**baseline)
    instance(base,"compat-quality",q["gpu"])
    for k in baseline:
        same(q["quality"][k],db["arms"][k]["quality"])
    return dict(alerts=alarms,scan=whole,prompt212_layer16=drift,quality=q,
                probe_digests=receipts)


def operator(base):
    op=load(base/"op.json")
    route=load(base/"routes.json")
    refs=load(base/"op-output.json")
    assert op["gpu"]==op["proof"]["gpu"]==route["gpu"]
    assert refs["timing_sha256"]==sha(base/"op.json") and len(refs["refs"])==3
    assert op["proof"]==route["proof"]
    assert len(set(builds(op["proof"])+builds(op["guard"])))==4
    assert op["proof"]["runtime"]==sha(HERE/"runtime.py")
    assert op["guard"]["path"]==sha(HERE/"float_path.py")
    assert (route["layer"],route["context"])==(47,32768)
    assert route["digests"]["pv"]==route["digests"]["pv_reuse"]
    assert route["digests"]["pv_legacy"]==route["digests"]["pv_legacy_reuse"]
    errors={}
    for key,rec in refs["refs"].items():
        name="post" if "/" not in key else "fp" if key.startswith("writer/fp-") else "raw"
        assert name not in errors
        path=base/"op-out"/key
        if not path.is_file():
            path=base/f"reference-{name}.json"
        ref=load(path)
        assert sha(path)==rec["ref_sha256"]
        assert rec["hashes"]==builds(op["guard" if name=="fp" else "proof"])
        assert ref["output_sha256"]==rec["output_sha256"]
        if name in ("raw","post"):
            # The compensated post-RoPE writer matches the production writer,
            # whereas the separate older encoder has a distinct fingerprint.
            key_route="pv" if name=="raw" else "pv_legacy"
            assert route["digests"][key_route]==ref["output_sha256"]
        assert ref["layer"]==47 and ref["context"]==32768 and ref["elements"]==33554432
        assert 0<=ref["pytorch_l2"]<.01
        errors[name]=ref["pytorch_l2"]
    assert set(errors)=={"post","raw","fp"}
    assert [(m["layer"],m["context"]) for m in op["measurements"]]==[
        (47,32768),(26,16384),(26,24576),(26,32768)]
    for m in op["measurements"]:
        assert m["from_projection"]["writer_bit_exact"]
        for boundary in (m,m["from_projection"]):
            for k,v in boundary["raw_ms"].items():
                assert len(v)==67 and min(v)>0 and np.isclose(np.median(v),boundary["median_ms"][k])
    tail=op["measurements"][0]
    stats=compare(base/"routes.json")
    same(stats,load(base/"routes-summary.json"))
    assert stats["n"]==108
    # Compare recalibration against the fastest full-cost FP16 route, never
    # against a convenient slower route or a vendor BF16-only claim.
    fastest=min(("fp16_paged","fp16_paged_no_meta","fp16_gather"),
                key=lambda k:stats["ms"][k]["mean"])
    return dict(gpu=op["gpu"],reference_l2=errors,real_output_elements=33554432,
                vs_matched_l2=tail["from_projection"]["vs_matched_l2"],
                vs_frozen_l2=tail["from_projection"]["algo_l2"],
                from_projection_ms=tail["from_projection"]["median_ms"],
                input_boundary=op["includes"],replays=stats["n"],vendor_route=fastest,
                fp16_ms=stats["ms"][fastest],r44_ms=stats["ms"]["pv"],
                speedup=stats["recalibrate"][fastest]["speed"])


def writer_proof(base,dispatch,board):
    writer=dispatch["ingress"]
    name=writer["mode"]
    assert name=="lane-const-split4-noedge-sub16" and writer["cases"]==48
    assert writer["writer"]!=writer["original"]
    for key,digest in zip(("main","guard","qa"),writer["evidence"],strict=True):
        path=base/("writer-"+key+".json")
        assert sha(path)==digest
        doc=load(path)
        assert doc["gpu"]==board and doc["checks"]==4 and len(doc["cases"])==16
        layers=(0,23,26,47) if key=="main" else (4,14,45,47)
        assert {(m["layer"],m["context"]) for m in doc["cases"]}=={
            (layer,step*8192) for layer in layers for step in range(1,5)}
        for m in doc["cases"]:
            pair=m["cases"]
            assert set(pair)=={"frozen",name}
            assert pair[name]["sha"]==writer["writer"] and pair["frozen"]["sha"]==writer["original"]
            assert pair[name]["mismatch"]==pair["frozen"]["mismatch"]==[]
    return writer["evidence"]


def engine(base,role,name,board):
    path=base/(name+".jsonl.gz")
    h,rows=read(path)
    assert ARMS[role]==name
    assert h["arm"]==("bf16" if role=="bf16" else "portable")
    assert all(r["mode"]==("frozen" if role=="bf16" else role) for r in rows)
    settings=dict(OPTIONS,worker_extension_cls="research.s5000_pv.natural.NaturalWorker")
    if role=="bf16":
        settings["model"]="/models/float"
    else:
        settings["attention_config"]={"backend":"TRITON_ATTN"}
    assert h["options"]==settings
    assert h["gpu"]==board and h["warmup"]==4 and h["first"]==0 and h["count"]==len(rows)==384
    assert not any(h.get(k) for k in ("scan","layer_audit","repeat_input","three_way","paired",
                    "frozen_pair","matched_pair","crossover","same_writer","budget51","int8_compatibility"))
    assert not {"crossover_slot","frozen_slot","matched_slot","guard_pair"} & h.keys()
    assert all("pair_position" not in x for x in rows)
    assert h.get("fp16_only",False)==(role=="matched")
    assert h["triton"]==("3.2.0" if role=="bf16" else "3.6.0")
    lock=load(LOCK)["image"]
    assert h["vllm"]==lock["vllm"] and h["torch"]==lock["torch"]
    result=dict(file=path.name,sha256=sha(path),requests=len(rows),
                graph_replays=sum(r["worker"]["graph_replays"] for r in rows))
    if role in ("candidate","matched"):
        proof=audit(base/"op.json",[path],base/"ir.json")
        assert proof["modes"]==[role]
        same(as_json(proof),load(base/("verified-"+name+".json")))
        pv=[row["worker"]["pv"] for row in rows]
        result["identity"]=proof["identity"]
        result["writer_checks"]=writer_proof(base,h["dispatch"],board)
        result["fp8_calls"]=sum(sum(map(len,x["used"].values())) for x in pv)
        result["fp16_calls"]=sum(sum(map(len,x["fp_used"].values())) for x in pv)
        assert result["fp8_calls"]==(135 if role=="candidate" else 0)*len(rows)
        assert result["fp16_calls"]==(57 if role=="candidate" else 192)*len(rows)
    else:
        assert "pv" not in h["dispatch"] and not any("pv" in row["worker"] for row in rows)
    return result


def repeatability(current,pair):
    """Check serial drift and token agreement without pooling prompts across runs."""
    from replicate65 import SAME,counts,read_arm
    from stability44 import summarize as blocks
    from stage35 import validate
    within={}
    runs={}
    for name,data,folder in (("handoff86",current,REVERSE),("handoff85",pair,BUNDLE)):
        table=data["results"]
        records={}
        for role,meta in table["metadata"].items():
            assert meta["file"]==ARMS[role]+".jsonl.gz"
            parsed,records[role]=validate(folder/meta["file"],"stage")
            same(parsed,meta)
        target=records.pop("candidate")
        runs[name]=(table["metadata"]["candidate"],target)
        within[name]={}
        for role,ref in records.items():
            rel=table["comparisons"]["candidate vs "+role]
            order=blocks(target,ref)
            score=counts(ref,target)
            assert score["all"]["identical_tokens"]==order["common_outputs"]==rel["same_tokens"]
            same(order["ratio_of_means"],rel["speedup"]["mean"])
            same([x[2] for x in order["ordered_64"]],rel["shard_speedup"])
            for task in ("hotpot","squad","lookup"):
                q=score[task]
                delta=rel["quality_delta_pp"]
                mean=100*(q["gain_em"]-q["loss_em"])/q["n"]
                same(float(mean),float(delta[task+"_EM"]["mean"]))
                key="lookup_field_hit" if task=="lookup" else task+"_token_F1"
                same(float(q["delta_pp"]),float(delta[key]["mean"]))
            within[name][role]=dict(scores=score,ordered=order)
    runs["solo77"]=read_arm(REVERSE.parent,"solo77","candidate")
    now,target=runs.pop("handoff86")
    across={}
    for name,(older,reference) in runs.items():
        assert older["sha256"]!=now["sha256"]
        assert (older["gpu"]==now["gpu"])==(name=="solo77")
        for key in (*SAME,"fp8_hashes","variant"):
            assert now.get(key)==older.get(key)
        across[name]=dict(earlier_sha256=older["sha256"],current_sha256=now["sha256"],
                          boards=[older["gpu"],now["gpu"]],scores=counts(reference,target))
    return dict(within=within,r44_replays=across)


def complete_pair(base=BUNDLE):
    """Only the two complete engines before the first frozen attempt are eligible."""
    if not __debug__ or base.resolve()!=BUNDLE:
        raise ValueError("Limited to the historical two-engine export")
    verify_live_export(base)
    op=operator(base)
    names=("bf16","candidate")
    engines={key:engine(base,key,ARMS[key],op["gpu"]) for key in names}
    results=analyze({key:base/(ARMS[key]+".jsonl.gz") for key in names},reps=20000)
    assert set(results["comparisons"])=={"candidate vs bf16"}
    return dict(operator=op,engines=engines,results=results,excluded=["frozen","fp16-pv"])


def summarize(base,reps=20000):
    if not __debug__:
        raise RuntimeError("Assertions required")
    op=operator(base)
    engines={role:engine(base,role,name,op["gpu"]) for role,name in ARMS.items()}
    fp=engines["matched"]["identity"]
    mixed=engines["candidate"]["identity"]
    assert fp["fp8"]==[] and fp["fp16"]==mixed["fp16"] and fp["writer"]==mixed["writer"]
    results=analyze({k:base/(v+".jsonl.gz") for k,v in ARMS.items()},reps=reps)
    host=load(base/"standalone-summary.json")
    assert host["n"]==384 and host["reps"]==reps and host["seed"]==results["seed"]
    assert set(host["arms"])=={"bf16","candidate","frozen"}
    for k in host["arms"]:
        same(results["metadata"][k],host["metadata"][k])
        same(results["arms"][k],host["arms"][k])
    for k,pair in host["comparisons"].items():
        same(results["comparisons"][k],pair)
    return dict(operator=op,engines=engines,results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",nargs="?",type=Path,default=REVERSE)
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--extras",action="store_true",help="Also verify capture and INT8 compatibility records")
    args=parser.parse_args()
    if args.directory.resolve()==BUNDLE:
        parser.error("The first board has a complete BF16 vs R44 pair only. Use --extras without a directory.")
    if args.extras and args.directory.resolve()!=REVERSE:
        parser.error("--extras requires the recorded export, not a new run")
    data=summarize(args.directory)
    out=args.directory/"close85.json"
    if args.directory.resolve()==REVERSE:
        verify_live_export(args.directory)
    if args.save:
        write_new(out,data)
    else:
        same(data,load(out))
    if args.extras:
        other=diagnostics()
        same(other,load(BUNDLE/"diagnostics.json"))
        print("Layer comparisons",other["scan"]["summary"]["all"]["n"],"diagnostic quality pairs",other["quality"]["n"])
        pair=complete_pair()
        same(pair,load(BUNDLE/"pair85.json"))
        assert load(REVERSE/"instance-bf16.json")["pci_bus"]!=load(BUNDLE/"instance-bf16.json")["pci_bus"]
        assert pair["operator"]["gpu"]!=data["operator"]["gpu"]
        assert pair["engines"]["candidate"]["identity"]==data["engines"]["candidate"]["identity"]
        same(repeatability(data,pair),load(REVERSE/"repeatability.json"))
        print("Supplementary pair only",pair["results"]["comparisons"]["candidate vs bf16"]["speedup"])
    for name,z in data["results"]["arms"].items():
        print(name,*(round(z["ms"][t]["mean"],3) for t in ("prefill","decode","wall")))
    print("R44 vs official BF16",data["results"]["comparisons"]["candidate vs bf16"]["speedup"])
