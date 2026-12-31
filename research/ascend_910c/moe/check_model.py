"""Verify model results and summarize paired distributions without exporting prompts."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import median

KEYS = ("prefill_s", "decode_s", "wall_s")
EXPECTED = "6592cdc84f13fea26a3470692333392fddc04efe224bae0f19ca4cf2f065e71b"


def verify_link(proof,link,rank):
    if not link:
        assert "link" not in proof
        return
    assert link["format"]=="bf16_token" and link["lanes"] in (0,1,2,4,8,16,32)
    count=proof["layers"]["down"]
    assert count>0 and proof["tp"]>count
    expected=dict(rank=rank,sent=count,other=proof["tp"]-count,
                  binary=link["binary"],lanes=link["lanes"],private_bytes=8192)
    if "pull_width" in link:
        tail=proof["link"]["tail"]
        assert link["lanes"]==2 and link["pull_width"] in (128,256,512)
        assert isinstance(tail,str) and len(tail)==64 and all(c in "0123456789abcdef" for c in tail)
        expected.update(stores=count,pull_width=link["pull_width"],tail=tail)
    assert proof["link"]==expected


def verify_packet(parts,packet,rank,audit,calls):
    proof=parts["x4"]
    assert proof["rank"]==rank and proof["objects"]==packet["objects"]
    assert parts["complete"]==proof["paired"]==proof["exchanges"]==calls*parts["layers"]
    assert proof["values"]==parts["layers"]*32768*2048
    assert proof["verified"]==(parts["layers"] if audit else 0)
    assert proof["private_bytes"]==2*(4096*2+64)*(32768*(2048//calls)//4096)


def check_read_only(left,right,plan):
    """Both linked graphs must differ only in Gate object and selected depth."""
    import copy
    assert left["tag"]=="moe" and right["tag"]=="moe_link"
    a,b=copy.deepcopy(left["proof"]),copy.deepcopy(right["proof"])
    assert a["options"]["gate"] is True and b["options"]["gate"]==plan["graph"]["gate"]
    old=a["objects"].pop("moe_gate_stream")
    new=b["objects"].pop("moe_read_"+b["options"]["gate"])
    assert old==plan["objects"]["moe_cube.o"] and new==plan["objects"]["moe_read.o"] and new!=old
    for spec in (a,b):
        spec["options"].pop("gate")
        spec.pop("separate_pool_bytes",None)
    assert a==b and "link" in a


def validate(row, plan, name, fixed=True):
    assert row["host_proof"] == [[0, 127, 127], [1, 127, 127]]
    assert row["decode_graph_replays"] == 127
    assert bool(row["fixed_decode_workers"]) == fixed
    assert min(row[t] for t in KEYS) > 0
    effective=name
    if plan.get("transport_panel"):
        import moe_contrast
        plan,effective=moe_contrast.view(plan,name)
    workers = row["pv_workers"]
    assert [w["rank"] for w in workers] == [0, 1]
    for w in workers:
        assert w["mode"] == "guard"
        assert sum(v == EXPECTED for _, _, v in w["hits"]) == 108
        assert len({(i, c) for i, c, _ in w["hits"]}) == 48 * 3
        info = w["moe"]
        assert info["rank"] == w["rank"] and info["choice"] == name
        assert all(info["layers"][k] == 48 for k in ("dispatch", "gate", "down", "tp"))
        assert info["shapes"]["gate"] == [262144, 2048]
        assert info["shapes"]["down"] == [262144, 384]
        for key, script in (("worker", "moe_live.py"), ("candidate", "moe_variant.py")):
            assert info["loaded"][key] == plan["staged"][script]
        assert info["loaded"]["down"] == w["reduction"]["binary"]
        assert info["loaded"]["vector"] == w["arithmetic"]["binary"]
        if plan.get("activation"):
            v=info["actual"]["activation"]
            active=name not in ("base","previous")
            cfg=plan["activation"]
            if plan.get("layout") and name==plan["candidate"]:
                cfg=plan["layout"]
                assert cfg["shape"]==[8,12,32768,32] and cfg["group"]==32768
                assert cfg["binary"]==plan["objects"]["blocked.o"]!=plan["activation"]["binary"]
                assert plan["mixed_down"]["settings"]["load_mode"] in ("tiles","tileskeep")
                assert info["actual"]["layout"]==dict(shape=cfg["shape"],same_storage=v["layers"])
            else:
                assert "layout" not in info["actual"]
            assert v["binary"]==info["loaded"]["vector"]==cfg["binary" if active else "reference"]
            assert v["symbol"]==(cfg["symbol"] if active else "flagos_swiglu_band_div")
            assert v["layers"]==list(range(info["layers"]["gate"]))
            assert v["verified"]==(v["layers"] if active and info["probe"]=="audit" else [])
        if plan.get("mixed_down"):
            parent = name=="parent" and bool(plan.get("down_control"))
            spec = plan["down_control" if parent else "mixed_down"]
            live = parent or effective in (plan["candidate"],"previous")
            assert info["loaded"]["down"] == spec["binary" if live else "reference"]
            count = spec.get("parts",1)
            if count>1 and live:
                parts=info["actual"]["columns"]
                assert parts["layers"]==info["layers"]["tp"] and parts["additional_weights"]==0
                groups=None if parent else plan.get("tp_groups")
                if groups:
                    assert parts["packed"] and count==sum(groups) and min(groups)>0
                    assert parts["transport"]==dict(groups=groups,sent=[parts["layers"]]*len(groups),
                                                    elements=parts["layers"]*32768*2048)
                else:
                    assert "transport" not in parts
                policy=spec.get("policy")
                if policy:
                    import moe_policy
                    moe_policy.validate(spec,parts,info["layers"]["down"])
                    if "plane" in spec:
                        assert spec["plane"]==moe_policy.plane_spec(spec["plane"]["mode"],plan["objects"])
                        assert parts["scratch"]["allocations_checked"]==(parts["layers"] if info["probe"]=="audit" else 0)
                    calls=len(policy["planes"])
                else:
                    calls=len(groups) if groups else count
                packet=None if parent else plan.get("tp_x4")
                if packet:
                    assert not groups and parts["packed"] and parts["collectives"]==0
                    verify_packet(parts,packet,w["rank"],info["probe"]=="audit",calls)
                else:
                    assert "x4" not in parts
                    assert parts["complete"]==parts["collectives"]==calls*parts["layers"]
                if plan.get("fold") and (not parent or plan.get("comparison") in ("tp_only","weight_only","policy_only")):
                    n=parts["layers"]
                    assert parts["fold"]==dict(kind=plan["fold"],hits=n,binary=plan["objects"]["moe_fold.o"],
                                                exact=n if info["probe"]=="audit" else 0)
                else:
                    assert "fold" not in parts
                if not policy:
                    expected=dict(width=2048//count,down=info["loaded"]["down"],
                                  restore=packet["objects"]["x4_fused.o"] if packet else spec["restore"])
                    if "weight_layout" in spec["settings"]:
                        expected["weight_layout"]=spec["settings"]["weight_layout"]
                    assert parts["objects"]==[expected]
            else:
                assert "columns" not in info["actual"]
            if live and info["probe"] == "audit":
                assert info["actual"]["down_exact"] == list(range(48))
        if plan.get("nz_storage"):
            layout=plan["nz_storage"]
            storage=info["actual"]["nz_storage"]
            hit=name==plan["candidate"] or (name=="parent" and plan.get("comparison")=="policy_only")
            layers=info["layers"]["down"]
            count=layers if layout["mode"]=="paired" else 0
            size=layers*128*384*2048
            assert storage["mode"]==layout["mode"] and storage["format"]==29
            assert storage["direct_layers"]==(layers if hit else 0)
            assert storage["layout"]==(layout["layout"] if hit else "packed")
            assert storage["original_layers"]==storage["same_storage_layers"]==layers
            assert storage["copies"]==count and storage["copy_bytes"]==count*128*384*2048
            assert storage["original_bytes"]==size and storage["reserved"]>=storage["allocated"]>=size
            assert info["shapes"]["packed"]==([128,384,2048] if hit else [128,8,3,256,128])
        if plan.get("epilogue") and name!="base":
            info_norm=info["actual"]["epilogue"]
            policy=plan["epilogue"]
            if name=="parent" and policy=="packed" and not plan.get("down_control"):
                policy="both"
            assert info_norm["mode"]==policy
            assert info_norm["post"]==info["layers"]["dispatch"]
            assert info_norm["qkv_links"]==info["layers"]["tp"]-1
            assert info_norm["after_tp"]==int(policy!="post")
            calls=info_norm["post"]+info_norm["after_tp"]
            pins={plan["objects"]["moe_norm.o"]}
            qkv_pin=info_norm["qkv_reference"]
            if policy=="packed":
                qkv_pin=plan["objects"]["moe_qkv.o"]
                pins.add(qkv_pin)
                calls+=info_norm["qkv_links"]
            assert all(q["binary_sha256"]==qkv_pin for q in row["qkv_workers"])
            assert info_norm["verified"]==(calls if info["probe"]=="audit" else 0)
            assert set(info_norm["objects"].values())==pins
            assert info["actual"].get("columns",{}).get("packed",False)==(policy=="packed")
        if plan.get("graph"):
            g=info["actual"]["graph"]
            joint=name==plan["candidate"] or (name=="parent" and plan.get("comparison")=="policy_only")
            link=plan.get("decode_link") if joint else None
            secondary=name=="parent" and bool(plan.get("parent_graph"))
            assert g["tag"]==("down" if name=="base" else "moe_link" if link and not secondary else "moe")
            if name!="base":
                proof=g["proof"]
                options=plan["parent_graph"] if secondary else plan["graph"]
                assert proof["options"]==options
                if type(options.get("gate")) is str:
                    symbol="moe_read_"+options["gate"]
                    assert proof["objects"][symbol]==plan["objects"]["moe_read.o"]
                verify_link(proof,link,w["rank"])
                assert proof["attention_layers"]==48 and proof["entries"]==1
                assert set(proof["layers"])==set(plan["graph"])
                assert set(proof["layers"].values())=={48}
                assert proof["objects"] and set(proof["objects"].values())<=set(plan["objects"].values())
        if name != "base":
            actual = info["actual"]
            assert actual["algorithm"] == (plan["candidate"] if name in ("parent","previous") else effective)
            assert actual["coverage"] == list(range(48))
            if plan.get("prefix"):
                assert actual["histogram"] == plan["prefix"]
                assert "moe_prefix_"+plan["prefix"] in actual["objects"]
            if actual.get("ends_reused"):
                assert actual["ends_reused"] == actual["coverage"]
            if actual.get("topk"):
                assert actual["topk"] == actual["coverage"]
            if info["probe"] == "audit":
                assert actual["exact"] == actual["coverage"]
                if actual.get("topk"):
                    assert actual["topk_verified"] == actual["coverage"]
            assert actual["objects"] and set(actual["objects"].values()) <= set(plan["objects"].values())
    assert workers[0]["moe"]["loaded"] == workers[1]["moe"]["loaded"]


def dist(a, b, sign):
    assert len(a) == len(b) == len(sign) and a
    d = [x-y for x, y in zip(a, b)]
    rng = Random(910)
    boot = sorted(median(rng.choices(d, k=len(d))) for _ in range(5000))
    return dict(base_ms=median(a), candidate_ms=median(b), speedup=median(a)/median(b),
                saved_ms=median(d), win=sum(x > 0 for x in d),
                ci95_ms=[boot[125], boot[4874]],
                order_ms=[median([x for x,y in zip(d,sign) if y == k]) for k in (True, False)
                          if k in sign])


def windows(result,plan):
    name=plan["candidate"]
    order=("parent",name,name,"parent")
    reduced=[]
    record=result["link_windows"]
    assert len(record)==20
    for j,entry in enumerate(record):
        arm=order[j%4]
        raw=j>=16
        i=j-16 if raw else j
        assert (entry["arm"],entry["raw"],entry["index"])==(arm,raw,i)
        row=entry["request"]
        validate(row,plan,arm)
        assert row["output_token_sha256"]==result["trajectory_sha256"]
        endpoints=entry["endpoints"]
        assert [x["rank"] for x in endpoints]==[0,1]
        durations=[]
        for e in endpoints:
            steps=e["steps"]
            assert len(steps)==127 and e["trace"]==raw
            assert [p["step"] for p in steps]==list(range(1,128))
            assert steps[0]["device_inter_step_ms"] is None
            assert all(v["device_step_ms"]>0 and (j==0 or v["device_inter_step_ms"]>=0)
                       for j,v in enumerate(steps))
            durations.append([[z["device_step_ms"],z["device_inter_step_ms"]] for z in steps])
        reduced.append(dict(arm=arm,raw=raw,index=i,device=durations,host_ms=row["decode_s"]*1000,
                            output=row["output_token_sha256"],replays=row["decode_graph_replays"]))
    return reduced


def rank_pairs(controls,candidates):
    """The host checker also runs under the 3.9 Python shipped on the server."""
    for workers in (controls,candidates):
        if [worker["rank"] for worker in workers]!=[0,1]:
            raise ValueError("expected one ordered pair of TP ranks in each arm")
    return ((controls[r],candidates[r]) for r in (0,1))


def summarize(result):
    assert result["completed"] and result["kv_install"] == result["kv_after"]
    config = result["config"]
    assert (config["graph"], config["input_tokens"], config["output_tokens"],
            config["prefill_chunk"]) == ("FULL_DECODE_ONLY", 32768, 128, 32768)
    engine = config["config"]
    assert not engine["enable_prefix_caching"] and not engine["enforce_eager"]
    assert (engine["tensor_parallel_size"], engine["max_num_seqs"]) == (2, 1)
    plan = result["moe_plan"]
    assert plan["attention"] == EXPECTED and result["physical_board"] == plan["board"]
    assert result["physical_devices"] == plan["devices"] == [plan["board"]*2, plan["board"]*2+1]
    if plan.get("graph"):
        graphs={"base":"down",plan["candidate"]:"moe_link" if plan.get("decode_link") else "moe"}
        if plan.get("transport_panel"):
            import moe_contrast
            graphs.update(dict.fromkeys(moe_contrast.EXTRA,"moe"))
        if plan.get("down_pairs"):
            graphs["parent"]=(graphs[plan["candidate"]] if plan.get("comparison")=="policy_only"
                              and not plan.get("parent_graph") else "moe")
        if plan.get("activation_pairs"):
            graphs["previous"]="moe"
        assert result["moe_graphs"]==graphs
        assert "decode_graph_for_both_arms" not in result
    else:
        assert result["decode_graph_for_both_arms"] == "down"
    short = dict(board=plan["board"], devices=plan["devices"], bundle=plan["source"],
                 mode=plan["mode"], choice=plan["candidate"], attention=plan["attention"])
    expected_arms = {"base",plan["candidate"]}
    if plan.get("transport_panel"):
        import moe_contrast
        expected_arms.update(moe_contrast.EXTRA)
        assert plan["tp_x4"] and plan["mode"]=="panel"
        short["transport_panel"]=plan["transport_panel"]
        records=result["evaluation"]["transport_pairs"]
        assert result["evaluation"]["requests"]==len(records)>0 and len(records)%6==0
        short["transport_pairs"]=records
    if plan.get("down_pairs"):
        expected_arms.add("parent")
    if plan.get("activation_pairs"):
        expected_arms.add("previous")
    assert set(result["checks_moe"]) == expected_arms
    short["commit"] = plan.get("commit")
    short["contract"] = {key:config[key] for key in ("graph","input_tokens","output_tokens","prefill_chunk")}
    short["trajectory"] = result["trajectory_sha256"]
    short["compiled"] = plan.get("objects",{})
    if plan.get("fold"):
        short["fold"]=plan["fold"]
    if plan.get("nz_storage"):
        short["nz_storage"]=plan["nz_storage"]
    if plan.get("comparison"):
        assert plan["fold"] and plan["down_pairs"] and plan["mode"]=="pair"
        a,b=plan["down_control"],plan["mixed_down"]
        assert a["parts"]==b["parts"] and a["restore"]==b["restore"]
        if plan["comparison"] in ("metadata_only","tp_only"):
            assert a==b
            assert bool(plan.get("tp_groups") or plan.get("tp_x4") or plan.get("decode_link"))==(plan["comparison"]=="tp_only")
        elif plan["comparison"]=="policy_only":
            if a["manifest"]!=b["manifest"]:
                from moe_policy import producer_swap
                assert not plan.get("parent_graph")
                assert a.get("plane")==b.get("plane")
                short["intervention"]=producer_swap(a,b,blocked=bool(plan.get("layout")))
            elif plan.get("parent_graph"):
                assert a==b and plan["parent_graph"]==dict(plan["graph"],gate=True)
                short["intervention"]="gate_read"
            elif b.get("plane"):
                old,new=a.copy(),b.copy()
                assert old.pop("plane",None)!=new.pop("plane") and old==new
                short["intervention"]="reclaim"
            else:
                assert a["settings"]==b["settings"] and a["policy"]!=b["policy"]
            assert plan["decode_link"] and plan["nz_storage"]["mode"]=="paired"
            for p,q in rank_pairs(result["checks_moe"]["parent"]["pv_workers"],
                                  result["checks_moe"][plan["candidate"]]["pv_workers"]):
                left=p["moe"]["actual"]["graph"]
                right=q["moe"]["actual"]["graph"]
                if plan.get("parent_graph"):
                    check_read_only(left,right,plan)
                else:
                    assert left==right
        elif plan["comparison"]=="weight_only":
            assert plan["nz_storage"]["mode"]=="paired" and a["binary"]!=b["binary"]
            assert b["settings"]==dict(a["settings"],weight_layout=plan["nz_storage"]["layout"])
        else:
            assert plan["comparison"]=="schedule_and_metadata" and a["binary"]!=b["binary"]
        short["comparison"]=plan["comparison"]
    if plan.get("decode_link"):
        short["decode_link"]=plan["decode_link"]
        closed=result["link_close"]
        for k,z in enumerate(closed):
            proof=result["checks_moe"][plan["candidate"]]["pv_workers"][k]["moe"]["actual"]["graph"]["proof"]
            closed_witness=dict(rank=k,closed=True,sent=proof["link"]["sent"])
            if plan.get("parent_graph"):
                closed_witness["control"]=dict(closed=True,sent=proof["link"]["sent"])
            assert z==closed_witness
        assert len(closed)==2
        short["link_close"]=closed
    if plan.get("link_windows"):
        assert plan["mode"]=="pair" and plan["decode_link"] and plan["comparison"]=="tp_only"
        short["windows"]=windows(result,plan)
    if plan.get("tp_x4"):
        assert not plan.get("tp_groups") and plan["tp_x4"]["format"]=="bf16_x4_32"
        short["tp_x4"]=plan["tp_x4"]
        closed=result["peer_close"]
        assert [item["rank"] for item in closed]==[0,1]
        assert all(item["closed"] and item["requests"]>0 for item in closed)
        assert closed[0]["requests"]==closed[1]["requests"]
        if plan["mode"]=="pair":
            assert closed[0]["requests"]==1+plan["warmups"]+plan["rounds"]+plan["natural"]+plan.get("down_pairs",0)
        if plan.get("transport_panel"):
            assert closed[0]["requests"]==1+plan["warmups"]+len(records)
        short["peer_close"]=closed
    if plan.get("tp_groups"):
        short["tp_groups"]=plan["tp_groups"]
    if plan.get("mixed_down"):
        short["mixed_down"] = plan["mixed_down"]
        if plan.get("layout"):
            short["layout"]=plan["layout"]
        if plan.get("down_control"):
            short["down_control"] = plan["down_control"]
    for name, row in result["checks_moe"].items():
        validate(row, plan, name)
        short.setdefault("audit", {})[name] = [w["moe"] for w in row["pv_workers"]]
    name = plan["candidate"]
    if plan.get("capture_norm"):
        validate(result["norm_moe"],plan,"base")
        short["norm"]=[w["moe"]["actual"]["norm"] for w in result["norm_moe"]["pv_workers"]]
        assert all(w["layers"]==sorted(plan["layers"]) for w in short["norm"])
    for key in ("capture_moe", "trace_witness", "audit_moe", "decode_capture"):
        if key in result:
            validate(result[key], plan, "base" if key == "capture_moe" else name)
            short[key] = [w["moe"] for w in result[key]["pv_workers"]]
    if plan["mode"]=="decode" and plan.get("panel"):
        case=plan["panel"]
        rows=result["additional_decode"]
        assert len(rows)==case["last"]-case["first"] and len({x["key"] for x in rows})==len(rows)
        short["additional_decode"]=[]
        for i,x in enumerate(rows,1):
            row=x["row"]
            validate(row,plan,name,fixed=False)
            assert len(row["pv_workers"])==len(short["decode_capture"])==2
            assert all(w["moe"]["actual"]["decode"]==ref["actual"]["decode"]
                       for w,ref in zip(row["pv_workers"],short["decode_capture"]))
            short["additional_decode"].append(dict(index=i,domain=x["domain"],key=x["key"],
                output=row["output_token_sha256"],replays=row["decode_graph_replays"]))
    if plan["mode"] == "pair":
        comparisons=[("samples", plan["rounds"]), ("free_output", plan["natural"])]
        if plan.get("down_pairs"):
            comparisons.append(("down_samples",plan["down_pairs"]))
        if plan.get("activation_pairs"):
            comparisons.append(("activation_samples",plan["activation_pairs"]))
        for key, length in comparisons:
            ref={"down_samples":"parent","activation_samples":"previous"}.get(key,"base")
            pairs = result[key]
            assert len(pairs) == length
            if not pairs:
                continue
            for i, pair in enumerate(pairs):
                assert pair["order"] == ([ref,name] if i % 2 == 0 else [name,ref])
                for arm in (ref,name):
                    validate(pair[arm], plan, arm, key != "free_output")
                    if key != "free_output":
                        assert pair[arm]["output_token_sha256"] == result["trajectory_sha256"]
                assert pair["token_equal"] == (pair[ref]["output_token_sha256"]==pair[name]["output_token_sha256"])
            short[key] = dict(reference=ref, pairs=length, token_equal=sum(pair["token_equal"] for pair in pairs))
            for metric in KEYS:
                short[key][metric] = dist([1000*p[ref][metric] for p in pairs],
                                          [1000*p[name][metric] for p in pairs],
                                          [p["order"][0] == ref for p in pairs])
            short[key]["timings_ms"] = [
                [int(pair["order"][0] == ref),int(pair["token_equal"]),
                 *[round(pair[arm][metric]*1e3,6) for arm in (ref,name) for metric in KEYS]]
                for pair in pairs]
            short[key]["peak_reserved_bytes"] = {
                k:max(w["moe"]["max_reserved"] for p in pairs for w in p[k]["pv_workers"])
                for k in (ref, name)}
            short[key]["peak_allocated_bytes"] = {
                k:max(w["moe"]["max_allocated"] for p in pairs for w in p[k]["pv_workers"])
                for k in (ref, name)}
    return short


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("validation requires assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(json.loads(args.result.read_bytes())), indent=2))
