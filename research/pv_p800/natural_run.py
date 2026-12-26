"""Use exact T150 inputs, score at first EOS, generate all 128 tokens."""
import hashlib
import json
import pathlib
import tempfile

from p800_portable_progress import token_hash, publish


def cases(model):
    from transformers import AutoTokenizer
    from stage_eval import TOKENIZER, prepare
    from stage_lookup import example

    assert hashlib.sha256((model / "tokenizer.json").read_bytes()).hexdigest() == TOKENIZER
    tok = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    plan = json.loads(pathlib.Path(__file__).with_name("stage_plan.json").read_text())
    assert len(set(plan["shards"])) == len(plan["shards"])
    assert 1 <= plan["limit"] <= 64
    for shard in plan["shards"]:
        with tempfile.TemporaryDirectory() as tmp:
            prepare(pathlib.Path("/cases"), shard, pathlib.Path(tmp))
            rows = json.loads((pathlib.Path(tmp) / "stage_inputs.json").read_text())
        for index, item in enumerate(rows[:plan["limit"]]):
            if item[0] == "lookup":
                item[1:] = example(tok, item[1])
            assert len(item[1]) == 32768
            digest = token_hash(item[1])
            assert plan["inputs"][64 * shard + index] == digest, (shard, index, digest)
            yield tok, shard, index, item, digest


def run(engine, args, rpc, report, warmup, ask):
    from stage_eval import grade

    engine._p800_natural_sampling = True
    assert rpc(engine, "set_p800_natural_sampling", True) == [0]
    for k in ("input_sha256", "output_sha256"):
        report.pop(k, None)
    report["natural"] = True
    report["method"] = "greedy; ignore EOS to 128; grade only before EOS"
    report["samples"] = []
    report["warmup"] = []
    plan = json.loads(pathlib.Path(__file__).with_name("stage_plan.json").read_text())
    for i in (range(-4,0) if args.arm=="portable" else range(2)):
        # Capture calibration on the independent fixed warm-up, never on
        # a scored request. A captured run is not performance evidence.
        if i == -1 and plan.get("capture") and not plan.get("domains"):
            assert rpc(engine,"set_p800_compact_contexts",(8192,16384,24576,32768),plan["capture"]) == [0]
            report["captured"] = plan["capture"]
        print("PV_NATURAL_WARMUP", args.arm, i,flush=True)
        probe = plan.get("drift") and i==(-1 if args.arm=="portable" else 1)
        if probe:
            assert rpc(engine,"observe_pv_layers",plan["drift"],True)==[0]
        row = ask(warmup, i)
        if probe:
            report["probe"]=rpc(engine,"observe_pv_layers",plan["drift"],False)[0]
            print("TRACE_CAPTURED",report["probe"],flush=True)
        assert len(row.pop("natural_token_ids")) == 128
        report["warmup"].append({"wall_s": row["wall_s"]})
    if plan.get("qa_check"):
        from qa_check import capture
        return capture(engine,args,rpc,report,ask,cases(args.tokenizer))
    if plan.get("domains"):
        import domain_capture
        return domain_capture.run(engine,args,rpc,report,ask,plan["domains"],plan["capture"])
    shadow=plan.get("shadow",False)
    if shadow:
        report["untimed_pv_shadow"]=True
        assert rpc(engine,"enable_pv_counterfactual")==[0]
        path=pathlib.Path(args.output).with_suffix(".shadow.jsonl")
        path.touch(exist_ok=False)
    stream=cases(args.tokenizer)
    repeat=pathlib.Path(__file__).with_name("repeat_same_inputs").is_file()
    layout=pathlib.Path(__file__).with_name("repeat_layout_audit").is_file()
    if layout:
        assert not repeat and args.arm=="portable"
        report["untimed_layout_audit"]=True
        repeat=True
    if repeat:
        from itertools import chain
        assert not shadow and not plan.get("switch") and not plan.get("capture")
        assert not plan.get("drift") and plan["limit"] in (4,16)
        copies=8 if layout else 4
        report["repeat_without_switch"]=copies
        previous=[]
        stream=chain.from_iterable((case,)*copies for case in stream)
    if plan.get("switch"):
        from crossover import pairs
        stream=pairs(stream,engine,rpc,report,ask,warmup,plan.get("factorial",False))
    for tok, shard, idx, item, digest in stream:
        if layout:
            # Record each unique run. Never pass a preferred physical page
            # or assume a particular period of the allocator here.
            assert rpc(engine,"begin_route_layout_audit","record",0)==[0]
        row = ask(item[1], idx)
        if layout:
            (observation,) = rpc(engine,"finish_route_layout_audit")
            assert observation["pages"]==257 and observation["logits"]["rows"]==128
            assert rpc(engine,"set_p800_logit_audit","disabled")==[0]
        ids = row.pop("natural_token_ids")
        audit = row["audit"]
        assert audit["natural_sampling"] and len(ids) == 128
        assert audit["graph_replays"] == 127
        assert audit["scheduled_items"] in ([8192]*4 + [1]*127, [8192]*4 + [1]*127 + [0])
        assert token_hash(ids) == row["output_token_sha256"]
        result = {k: row[k] for k in (
            "prefill_s", "decode_s", "wall_s", "output_token_sha256", "tpot_ms",
            "long_history_binaries", "long_history_sha256", "long_mixed_launches",
            "prefill_repair_copy", "bounded_routes", "pv_dispatch", "repair_merges", "repair_targeted") if k in row}
        result.update(unique_tokens=len(set(ids)), first_token_hash=token_hash(ids[:1]),
                      max_count=max(ids.count(t) for t in set(ids)))
        result.update(shard=shard, index=idx, domain=item[0], input_hash=digest,
                      graph_replays=audit["graph_replays"], score=grade(tok, item, ids))
        if repeat:
            # Compare the sequences inside the worker process. Retain only
            # equality and prefix lengths, never a generated token list.
            if layout:
                result["page_order"]=observation["page_order_sha256"]
                result["full_logits"]=observation["logits"]["full_logits_sha256"]
            pos=len(report["samples"])%copies
            if not pos:
                previous.clear()
            else:
                assert report["samples"][-1]["input_hash"]==digest
            used=result["score"]["response_tokens"]
            assert 0<=used<=len(ids)==128 and len(previous)==pos
            result["common_prefix"]=[next((t for t,(x,y) in enumerate(zip(v,ids)) if x!=y),128)
                                     for v,_ in previous]
            result["same_graded_ids"]=[v[:u]==ids[:used] for v,u in previous]
            previous.append((list(ids),used))
        if args.arm == "portable":
            assert row["projection_arm"]=="candidate"
            assert row["long_mixed_launches"]=={24576:96,32768:96}
            dispatch = audit["portable_prefill_dispatch"]
            result["qk_calls"] = dispatch["prefill_native_int8_qk"]
            if plan.get("guard_cross"):
                result["async_copies"]=[dispatch.get(f"prefill_early_flag_copy_{ctx}",0)
                                        for ctx in (8192,16384,24576,32768)]
            result["guard"] = {k:v for k,v in dispatch.items() if "fallback" in k}
        if shadow:
            (values,)=rpc(engine,"read_pv_counterfactual")
            assert values["binary"]==row["long_history_sha256"][32768]
            assert values["total_extra"]==192*(len(report["samples"])+1)
            with path.open("a") as f:
                f.write(json.dumps(dict(input_hash=digest,domain=item[0],shard=shard,index=idx,
                    token_hash=result["output_token_sha256"],**values),allow_nan=False)+"\n")
        report["samples"].append(result)
        print("PV_NATURAL", args.arm, shard, idx, item[0], result["score"]["correct"],
              round(result["wall_s"], 4), flush=True)
        publish(args.output, report)
    report["completed"] = True
    publish(args.output, report)
