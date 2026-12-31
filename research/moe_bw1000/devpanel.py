"""Developer gate, never a substitute for an untouched 384-item comparison."""
import argparse
import math
from collections import Counter
from pathlib import Path
import statistics as st
from tally import read,save,sha,split,stage,T


def review(run,*,primary=False):
    assert run["complete"] and run["natural"] and run["case_set"]==stage.PRIMARY
    assert run["sampling"]==dict(temperature=0.,min_tokens=0,max_tokens=128,ignore_eos=True)
    assert (run["input_tokens"],run["output_tokens"],run["chunk"])==(32768,128,8192)
    assert run["graph_mode"]==stage.GRAPH and run["dispatch"]["visible_devices"]==1
    assert all(run["options"][k]==v for k,v in stage.CHECKS.items())
    if primary:
        assert len(run["samples"])==384
    else:
        assert 0<len(run["samples"])<384
    for rec in run["samples"]:
        a=rec["audit"]
        assert [n for n in a["scheduled_items"] if n]==[8192]*4+[1]*127
        assert a["graph_replays"]==127 and a["frozen_output_steps"]==0
        assert all(0<rec[k]<600 and math.isfinite(rec[k]) for k in T)
    rows=run["samples"]
    order=[(r["shard"],r["index"],r["domain"],r["input_hash"]) for r in rows]
    assert len(set(v[-1] for v in order))==len(rows)
    counts=Counter(r["domain"] for r in rows)
    result=dict(n=len(rows),domains=dict(counts),correct={
        k:sum(int(r["score"]["correct"]) for r in rows if r["domain"]==k) for k in counts},
        mean_ms={k:st.fmean(r[k] for r in rows)*1e3 for k in T},
        median_ms={k:st.median(r[k] for r in rows)*1e3 for k in T},
        bus=run["dispatch"]["pci_bus_id"])
    if run["arm"]=="bf16":
        stage.verify_dispatch(run)
        assert run["aiter_prefill"]==192 and run["aiter_graph"]=={"1:10005+20000":48}
        assert run["solution"]=={"1":"10005+20000","8192":"13001+23001"}
        result.update({k:run[k] for k in ("solution","aiter_prefill","aiter_graph")})
    return result,order


def summary(path,model=None):
    base=path/"requests.json"
    fp=read(base)
    assert fp["arm"]=="bf16"
    ref,source=review(fp)
    data=dict(development=True,reference=sha(base),arms={"bf16":ref},replays=127)
    if model is None: return data
    m=model/"requests.json"
    arms,plan=split(m)
    data.update(source=sha(m),study=plan["study"]["source"],overrides=plan.get("decode_pair"))
    raw=arms["s296"]["samples"]
    for name,r in arms.items():
        res,case=review(r)
        assert case==source and ref["bus"]==res["bus"]
        res.update(speed_over_bf16={k:ref["mean_ms"][k]/res["mean_ms"][k] for k in T},
                   same_as_s296=sum(x["output_hash"]==y["output_hash"]
                                    for x,y in zip(r["samples"],raw,strict=True)),
                   gap_to_2p10_ms=res["mean_ms"]["wall_s"]-ref["mean_ms"]["wall_s"]/2.1)
        data["arms"][name]=res
    return data


def single_copy(paired,alone,registration=None):
    """Validate a reloaded single-slot engine. Only the paired run is a speed comparison."""
    full,plan=split(paired/"requests.json")
    compact,solo=split(alone/"requests.json")
    assert list(full)[0]=="s296" and len(full)==2
    name,=compact
    assert name==list(full)[1] and name.endswith("+cross")
    assert not plan["standalone"] and solo["standalone"] and solo["release_row_control"]
    assert solo["audit_dev"] and plan["telemetry"] and solo["telemetry"]
    primary=registration is not None
    if primary:
        import study_protocol
        lock=read(registration)
        key,s=study_protocol.validate_pair(paired,lock)
        assert key=="primary" and not plan["audit_dev"] and solo["pack_per_layer"]
        assert solo["primary_replica"]==dict(registration=sha(registration),primary=s["source"],
                                            identity=study_protocol.stamp(lock["identity"]),count=384)
        assert solo["replica_checkout"]["source"]==plan["study"]["source"]
        assert solo["replica_checkout"]["tree"]==plan["study"]["tree"]
        assert plan["ref"]["source"]==solo["ref"]["source"]
        assert plan["overlay"].keys()==solo["overlay"].keys()
        for k,digest in plan["overlay"].items():
            if k!="ffn_driver.py": assert solo["overlay"][k]==digest,k
        for k in ("binaries","norm","libraries"):
            assert plan["proof"][k]==solo["proof"][k],k
        assert plan["proof"].get("wave_budget")==solo["proof"].get("wave_budget")
        assert plan.get("encoding")==solo.get("encoding")
        assert plan.get("issue_serving")==solo.get("issue_serving")
        assert solo["packed_decode"]==plan["packed_decode"]
        assert solo["decode_pair"]==plan["decode_pair"]
    else:
        assert plan["audit_dev"] and not solo.get("primary_replica")
        for k in ("study","ref","overlay","launcher","runner","proof","decode_checked",
                  "packed_decode","decode_pair"):
            assert plan[k]==solo[k],k
    a=full[name]
    b=compact[name]
    assert a["ffn_graphs"]["overrides"]==b["ffn_graphs"]["overrides"]
    assert b["ffn_graphs"]["capture_slots"]==[1] and b["single_copy"]["copies"]==1
    reference,items=review(full["s296"],primary=primary)
    checks={}
    for k,x in (("paired",a),("standalone",b)):
        v,inputs=review(x,primary=primary)
        assert inputs==items and reference["bus"]==v["bus"]
        v["identical_to_s296"]=sum(l["output_hash"]==r["output_hash"]
                for l,r in zip(full["s296"]["samples"],x["samples"],strict=True))
        assert v["identical_to_s296"]==v["n"]
        assert v["correct"]==reference["correct"]
        checks[k]=v
    return dict(development=not primary,source=plan["study"]["source"],name=name,proof=plan["proof"]["sha256"],
                driver_revision=solo["study"]["source"],binding=solo.get("primary_replica"),
                paired_sha256=sha(paired/"requests.json"),solo_sha256=sha(alone/"requests.json"),
                packing=b["ffn_graphs"]["packing"],single_copy=b["single_copy"],
                paired_s296=reference,checked=checks,graph_replays=127)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("official",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--registration",type=Path,help="For the post-qualification single-copy primary replica only")
    p.add_argument("--single-copy",type=Path,help="Compare two development engines. First argument is the paired run.")
    a=p.parse_args()
    if a.single_copy:
        if a.model: p.error("choose either --model or --single-copy")
        save(a.dest,single_copy(a.official,a.single_copy,a.registration))
    else:
        if a.registration: p.error("registration only applies to --single-copy")
        save(a.dest,summary(a.official,a.model))
