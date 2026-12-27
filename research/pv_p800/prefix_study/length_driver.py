"""Matched prefixes of the project's fixed prompt. Same forced continuation.

A separate diagnostic, not a replacement for the staged 32K benchmark.
The vLLM graph, sampler and model capacity stay identical at every length.
"""
from hashlib import sha256
import json
from pathlib import Path
import statistics

TRACE=False
C=8192
CONTEXTS=(C,2*C,3*C,4*C)
STEM="p800_history_640_depth3"
ROOT=Path(__file__).resolve().parent.parent
METRICS=("prefill_s","decode_s","wall_s")


def event_rows(row,events,n):
    count=n//C
    assert n in CONTEXTS and len(events)==count+127
    assert [tuple(x[:2]) for x in events]==(
        [(f"P{j+1}",C) for j in range(count)]+[(f"D{j+1:03d}",1) for j in range(127)])
    row["phase_event_ms"]=events[:count]+[["D",127,sum(e[2] for e in events[count:])]]
    return row


def early(engine,rpc,row,n):
    for field,method in (("early_kv_launches","early_kv"),("persistent_event_launches","prefill_event")):
        (counts,)=rpc(engine,"read_p800_"+method+"_audit")
        assert counts=={ctx:48 for ctx in CONTEXTS[:2] if ctx<=n},(field,n,counts)
        row[field]=counts
    import pv_features
    if getattr(pv_features,"PREFIX_SAMPLE",0)==2:
        (direct,)=rpc(engine,"read_p800_direct_query_audit")
        assert direct==row["early_kv_launches"], (n,direct)
        row["direct_query_native_launches"]=direct
    return row


def history(engine,rpc,row,n):
    for field,method in (("long_mixed_launches","read"),("long_history_binaries","read_history_binaries"),
                         ("long_history_sha256","read_history_sha256")):
        (row[field],)=rpc(engine,"configure_p800_long_stripes",method)
    return row


def route(engine,rpc,row,n,arm):
    layers=n//C*48
    (row["bounded_routes"],)=rpc(engine,"read_p800_bounded_routes")
    (projections,)=rpc(engine,"read_p800_prefill_projection")
    assert projections["calls"]==dict.fromkeys(("qkv","o","qscale"),layers), (n,projections)
    assert projections["checks"]=={} and projections["scaled_layers"]==48
    assert row["bounded_routes"]==dict(calls=layers if arm=="candidate" else 0,checks=0)
    row["projection_arm"]=arm
    row["projection"]=projections
    return row


def numbers(row,ctx,route_name,k640,natural=False):
    from p800_portable_progress import OUTPUT_HASH
    blocks=ctx//C
    audit=row["audit"]
    assert ctx in CONTEXTS and audit["graph_replays"]==127 and audit["frozen_output_steps"]==128
    assert audit.get("natural_sampling",False)==natural
    if natural:
        from p800_portable_progress import token_hash
        assert len(row["natural_token_ids"])==128
        assert row["output_token_sha256"]==token_hash(row["natural_token_ids"])
    else:
        assert row["output_token_sha256"]==OUTPUT_HASH
    seq=[C]*blocks+[1]*127
    assert audit["scheduled_items"] in (seq,seq+[0]),audit["scheduled_items"]
    events=row["phase_event_ms"]
    assert len(events)==blocks+1 and all(v[2]>0. for v in events)
    result=dict(ctx=ctx,route=route_name,events_ms=[v[2] for v in events],
                request_ticks=len(seq),graphs=audit["graph_replays"],forced=0 if natural else audit["frozen_output_steps"],
                output_hash=row["output_token_sha256"],**{k:row[k] for k in METRICS})
    if route_name=="official":
        return result
    from pv_features import POLICY, GUARD_OVERLAP
    counts=audit["portable_prefill_dispatch"]
    early_stages={c:48 for c in CONTEXTS[:2] if c<=ctx}
    late={c:96 for c in CONTEXTS[2:] if c<=ctx}
    assert row["early_kv_launches"]==row["persistent_event_launches"]==early_stages
    import pv_features
    if getattr(pv_features,"PREFIX_SAMPLE",0)==2:
        assert row["direct_query_native_launches"]==early_stages
        result["direct_sample"]=early_stages
    assert row["long_mixed_launches"]==late,(ctx,row["long_mixed_launches"])
    assert row["long_history_sha256"]==dict.fromkeys(late,k640),(ctx,row["long_history_sha256"])
    assert row["long_history_binaries"]==dict.fromkeys(late,STEM)
    assert counts["prefill_native_int8_qk"]==48*blocks,counts
    assert counts["prefill_visible_prefix_calibration_8192"]==48
    for c in CONTEXTS:
        expected=48*int(c<=ctx)
        for suffix in ["compact_tail","split_mass_write","early_flag_copy"]:
            got=counts.get(f"prefill_{suffix}_{c}",0)
            assert got==expected,(ctx,suffix,c,got)
        if c in late:
            assert counts.get(f"prefill_fused_kv_pages_{c}")==48
            assert all(counts.get(f"prefill_pv_budget_{c}_{i}")==1 for i in range(48))
    assert POLICY in (24,29) and GUARD_OVERLAP==1
    assert row["projection_arm"]==route_name and row["decode_metadata_reuse_counts"]["steps"]==127
    assert row["bounded_routes"]==dict(calls=blocks*48 if route_name=="candidate" else 0,checks=0)
    changes=[counts.get(name,0) for name in ("prefill_scale_layout","prefill_local_regroup","prefill_o_half_row")]
    if any(changes):
        for i,count in enumerate(changes):
            assert count in (0,48*(blocks if i==2 else min(blocks,2))),changes
        result["input_moves"]=changes
    result.update(int8_qk=counts["prefill_native_int8_qk"],policy=POLICY,early=row["early_kv_launches"],
                  calls=late,history=row["long_history_binaries"],binaries=row["long_history_sha256"],
                  repairs=[counts.get(f"prefill_compact_fallback_{c}",0) for c in CONTEXTS[:blocks]],
                  bounded=row["bounded_routes"]["calls"],projection=row["projection"]["calls"])
    return result


def schedule(rounds):
    for i in range(rounds):
        # A balanced Latin square over each four rounds, then the initial order.
        for h in (0,1,3,2):
            yield i,CONTEXTS[(i+h)%4]


def measure(ask,report,args,full_prompt):
    from p800_portable_progress import token_hash,publish
    assert len(full_prompt)==4*C and report["effective_graph_mode"]=="FULL_DECODE_ONLY"
    opts=report["options"]
    assert opts["max_num_batched_tokens"]==C and opts["max_num_seqs"]==1
    assert not opts["enable_prefix_caching"] and not opts["enforce_eager"]
    assert opts["max_model_len"]==4*C+128 and opts["block_size"]==128
    custom=args.arm=="portable"
    doc=dict(arm=args.arm,board=sha256(report["device_uuid"].encode()).hexdigest()[:12],
             version=report["vllm"],mode=report["effective_graph_mode"],repeats=args.repeats,
             settings={key:opts[key] for key in ("max_num_batched_tokens","max_num_seqs","block_size",
                  "enable_prefix_caching","max_model_len","num_gpu_blocks_override","tensor_parallel_size",
                  "dtype","async_scheduling","enforce_eager","enable_chunked_prefill")},
             checkpoints={k:token_hash(full_prompt[:k]) for k in CONTEXTS},
             done=False,warmups=[],rows=[])
    key=None
    if custom:
        key=sha256((ROOT/"long_variant"/(STEM+".xpubin")).read_bytes()).hexdigest()
        if "decode_native_counts" in report:
            doc["decode_native_counts"]=report["decode_native_counts"]
        if "live_decode_capture" in report:
            doc["live_decode"]=report["live_decode_capture"]
        doc.update(k640=key,short=sha256((ROOT/"p800_critical_early_kv.xpubin").read_bytes()).hexdigest())
    else:
        doc["weight"]=report["native_dispatch"]["dense_probe"]["parameters"]["weight"]
        assert doc["weight"]==("torch.bfloat16" if args.arm=="bf16" else "torch.int8")
    publish(args.output,doc)
    if Path(__file__).with_name("trace_first").exists():
        global TRACE
        r="candidate" if custom else "official"
        doc["mode_probe"]="xprofiler"
        span=int(Path(__file__).with_name("trace_first").read_text().strip() or C)
        assert span in CONTEXTS
        for j in range(2):
            TRACE=bool(j)
            doc["rows"].append(numbers(ask(full_prompt[:span],j,r),span,r,key))
        doc["done"]=True
        publish(args.output,doc)
        print("PX_TRACE",args.arm,doc["rows"][-1]["events_ms"],flush=True)
        return
    for i,ctx in [(-1,n) for n in CONTEXTS]+list(schedule(args.repeats)):
        order=("official",) if not custom else (("candidate","stock") if i%2 else ("stock","candidate"))
        for r in order:
            row=ask(full_prompt[:ctx],max(0,i),r)
            record=numbers(row,ctx,r,key)
            assert all(record[k]>0. for k in METRICS)
            doc["warmups" if i<0 else "rows"].append(dict(index=i,**record))
            print("PREFIX_RUN",args.arm,i,ctx,r,*[round(record[k],5) for k in METRICS],flush=True)
            publish(args.output,doc)
    doc["medians"]={}
    for ctx in CONTEXTS:
        rows=[r for r in doc["rows"] if r["route"]!="stock" and r["ctx"]==ctx]
        assert len(rows)==args.repeats
        doc["medians"][ctx]={k:statistics.median(r[k] for r in rows) for k in METRICS}
    doc["done"]=True
    publish(args.output,doc)
    print("PREFIX_COMPLETE",args.arm,json.dumps(doc["medians"]),flush=True)
