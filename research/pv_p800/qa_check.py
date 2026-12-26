"""Untimed evaluation audit, separate from timing and any calibration.

Capture all calls of the first occurrence of each task in shard 0. Keep
the tensors in the private run folder. The report contains hashes only.
"""
from pathlib import Path
from p800_portable_progress import publish, token_hash


def capture(engine,args,rpc,report,ask,stream):
    layers=list(range(192))
    contexts=(8192,16384,24576,32768)
    todo={"hotpot","squad","lookup"}
    report["untimed_qa_check"]=True
    report["qa_check"]=[]
    work=Path("/probe")
    for _,shard,index,item,digest in stream:
        assert shard==0
        task=item[0]
        if task not in todo:
            continue
        target=work/("qa-audit-"+task)
        src=work/"live-tensors"
        assert not src.exists() and not target.exists()
        assert rpc(engine,"set_p800_compact_contexts",contexts,layers)==[0]
        row=ask(item[1],index)
        ids=row.pop("natural_token_ids")
        audit=row["audit"]
        assert audit["natural_sampling"] and len(ids)==128
        assert audit["graph_replays"]==127 and row["projection_arm"]=="candidate"
        assert token_hash(ids)==row["output_token_sha256"]
        assert audit["scheduled_items"] in ([8192]*4+[1]*127, [8192]*4+[1]*127+[0])
        assert {s.name for s in src.glob("*.pt")}=={f"tail-layer-{i}.pt" for i in layers}
        src.rename(target)
        rec={k:row[k] for k in ("output_token_sha256","long_history_binaries","long_history_sha256",
                              "long_mixed_launches","pv_dispatch","prefill_repair_copy","repair_merges","repair_targeted")
             if k in row}
        rec.update(shard=shard,index=index,domain=task,input_hash=digest,graph_replays=127,
                   qk_calls=audit["portable_prefill_dispatch"]["prefill_native_int8_qk"])
        report["qa_check"].append(rec)
        print("PV_QA_DIAGNOSTIC",task,shard,index,len(layers),flush=True)
        publish(args.output,report)
        todo.remove(task)
        if not todo:
            break
    assert not todo
    report["completed"]=True
    publish(args.output,report)
