"""Real single-card A/B using W8A8 prefill hooks and the existing Decode graph."""

import argparse
import json
import statistics
from pathlib import Path

from bw1000_official_aiter_graph import publish, sample_request
from pv_common import BASE, add_evaluation, inputs, install, measure, rpc, sampler
from risk import first_layers


def pair(engine, report, rounds):
    assert not report["natural"]
    prompt, _ = inputs()
    params = sampler()
    report["arm"] = "interleaved"
    p = Path("paired.json")
    publish(p, report)
    # AB then BA. Warm-up and check both paths before retaining any times.
    for i in range(-2, rounds):
        for enabled in (False, True) if i % 2 == 0 else (True, False):
            arm = "pv" if enabled else "frozen"
            assert rpc(engine, "select_pv", enabled) == enabled
            item = sample_request(engine, prompt, params, i)
            item["arm"] = arm
            audit = item["audit"]
            assert (audit["pv"] is not None) == enabled
            assert audit["attention_kv_lengths"] == {k * 8192: 48 for k in range(1, 5)}
            if enabled:
                assert audit["pv"]["calls"] == sum(len(x) for x in report["coverage"].values())
                assert audit["pv"]["variant"] == report["variant"]
            else:
                assert (
                    audit["feature_dispatch"]["wave_fragment_schedule"] == 48
                    and audit["feature_dispatch"]["wave_token_query"] == 144
                )
            print(
                i,
                arm,
                *(round(item[k], 6) for k in ("prefill_s", "decode_s", "wall_s")),
                audit["pv"],
                flush=True,
            )
            report["warmup" if i < 0 else "samples"].append(item)
            publish(p, report)
    report["median"] = {
        arm: {
            k: statistics.median(r[k] for r in report["samples"] if r["arm"] == arm)
            for k in ("prefill_s", "decode_s", "wall_s")
        }
        for arm in ("pv", "frozen")
    }
    report["complete"] = True
    publish(p, report)
    print(report["median"], flush=True)


def profile_pair(engine, report):
    assert not report["natural"]
    # Trace separate requests only. Never include them in pair() or measure().
    assert rpc(engine, "select_pv", False) is False
    assert rpc(engine, "restore_trace_annotations")["enabled"]
    prompt, _ = inputs()
    for name, enabled in (("frozen", False), ("pv", True)):
        assert rpc(engine, "select_pv", enabled) == enabled
        assert rpc(engine, "start_native_profile", f"/work/{name}.trace.json") == 0
        try:
            row = sample_request(engine, prompt, sampler(), -3)
            assert (row["audit"]["pv"] is not None) == enabled
        finally:
            assert engine.collective_rpc("stop_native_profile", timeout=360) == [0]
        out = {k: report[k] for k in ("complete", "graph_mode", "binary", "stage", "policy", "coverage")}
        out.update(portable_capture=report["capture"], profiled=row, median=report["median"][name])
        publish(Path(f"{name}.json"), out)
        print("profile", name, row["audit"]["pv"], flush=True)


def front_pair(engine, report, rounds):
    """Isolate chunk 1. All later scopes stay on the same binary and variant."""
    assert not report["natural"] and rounds >= 4
    prompt, _ = inputs()
    params = sampler()
    arms = ("tail_three", "all_four")
    count = len(first_layers(report["variant"]))
    output = dict(
        policy=report["policy"],
        binary=report["binary"],
        stage=report["stage"],
        graph=report["graph_mode"],
        board=report["dispatch"]["pci_bus_id"],
        model="Qwen3-30B-A3B-Instruct-2507",
        chunk=report["chunk"],
        input_tokens=32768,
        output_tokens=128,
        rounds=rounds,
        complete=False,
        variant=report["variant"],
        samples=[],
        arms={},
    )
    traces = set()
    path = Path("first-pair.json")
    for i in range(-2, rounds):
        for take in (0, 1) if i % 2 == 0 else (1, 0):
            label = arms[take]
            policy = rpc(engine, "select_first", bool(take))
            assert policy["binary"] == report["binary"] and policy["stage"] == report["stage"]
            assert policy["variant"] == report["variant"]
            assert all(
                len(policy["coverage"][str(n)]) == (48 if n > 8192 else take * count)
                for n in (8192, 16384, 24576, 32768)
            )
            output["arms"][label] = policy["policy"]
            row = sample_request(engine, prompt, params, i)
            traces.add(row["output_token_sha256"])
            a = row["audit"]
            assert a["graph_replays"] == 127 and a["frozen_output_steps"] == 128
            assert [v for v in a["scheduled_items"] if v > 1] == [8192] * 4
            assert a["attention_kv_lengths"] == {j * 8192: 48 for j in range(1, 5)}
            assert a["feature_dispatch"].get("wave_token_query", 0) == 48 - count * take
            assert not a["feature_dispatch"].get("wave_fragment_schedule", 0)
            calls = a["pv"]
            assert calls["calls"] == 144 + count * take and calls["by_keys"].get(8192, 0) == count * take
            assert all(calls["by_keys"][n] == 48 for n in (16384, 24576, 32768))
            if i >= 0:
                item = {k: row[k] for k in ("prefill_s", "decode_s", "wall_s")}
                item.update(arm=label, round=i, pv=calls, graph_replays=127)
                output["samples"].append(item)
                publish(path, output)
    assert len(traces) == 1
    output["forced_trajectory"] = traces.pop()
    output["median"] = {
        arm: {
            k: statistics.median(t[k] for t in output["samples"] if t["arm"] == arm)
            for k in ("prefill_s", "decode_s", "wall_s")
        }
        for arm in arms
    }
    output["complete"] = True
    publish(path, output)
    print("first chunk comparison", output["median"], flush=True)
    rpc(engine, "select_first", True)
    rpc(engine, "select_pv", False)


def schedule_pair(engine, report, proof, args):
    """Fixed trajectory. Change only the HIP/Python variant between requests."""
    import hashlib

    from schedule_audit import analyze

    pair_ids = [args.schedule_pair, args.variant]
    keys = [8192, 16384, 24576, 32768]
    assert not any((args.natural, args.profile, args.solo, args.first_pair))
    assert args.keys == keys and args.tail == 256 and args.rounds >= 6 and args.rounds % 2 == 0
    assert pair_ids[0] != pair_ids[1]
    assert set(pair_ids) <= set(proof["args"]["variants"])
    assert all(t["tail"] == 256 and t["layer"] == 47 for t in proof["tests"])
    assert all(len(first_layers(v)) == 48 for v in pair_ids)
    for v in pair_ids:
        checked = {
            (t["keys"], t["dtype"]) for t in proof["tests"] if t["accuracy"][str(v)]["same_l2"] < 0.01
        }
        assert checked == {(n, dt) for n in keys for dt in ("fp16", "bf16")}
    prompt, _ = inputs()
    params = sampler()
    path = Path("schedule-pair.json")
    result = dict(
        ids=pair_ids,
        binary=report["binary"],
        stage=report["stage"],
        proof=hashlib.sha256(Path("/work/proof.json").read_bytes()).hexdigest(),
        board=report["dispatch"]["pci_bus_id"],
        graph_mode=report["graph_mode"],
        chunk=report["chunk"],
        n_in=len(prompt),
        n_out=128,
        rounds=args.rounds,
        policies={},
        samples=[],
        complete=False,
    )
    assert len(prompt) == 32768
    assert not rpc(engine, "select_pv", False)
    traces = set()
    for i in range(-2, args.rounds):
        for v in pair_ids if i % 2 == 0 else reversed(pair_ids):
            # Recreate the observer outside timing. Both paths reuse this
            # engine, weight pointers and Decode graph; no policy mutation.
            plan = rpc(engine, "arm_pv", v, keys, args.tail)
            assert plan["binary"] == result["binary"] and plan["stage"] == result["stage"]
            assert plan["coverage"] == report["coverage"] and plan["variant"] == v
            assert result["policies"].setdefault(str(v), plan["policy"]) == plan["policy"]
            assert rpc(engine, "select_pv", True)
            y = sample_request(engine, prompt, params, i)
            traces.add(y["output_token_sha256"])
            hit = y["audit"]
            assert hit["graph_replays"] == 127 and hit["frozen_output_steps"] == 128
            assert [s for s in hit["scheduled_items"] if s > 1] == [8192] * 4
            p = hit["pv"]
            assert hit["attention_kv_lengths"] == p["by_keys"] == dict.fromkeys(keys, 48)
            assert p["calls"] == 192 and p["variant"] == v
            assert not any(
                hit["feature_dispatch"].get(k, 0) for k in ("wave_token_query", "wave_fragment_schedule")
            )
            assert not rpc(engine, "select_pv", False)
            if i >= 0:
                row = {k: y[k] for k in ("prefill_s", "decode_s", "wall_s")}
                result["samples"].append(dict(round=i, variant=v, graph_replays=127, pv=p, **row))
                publish(path, result)
    assert len(traces) == 1
    result.update(forced_trajectory=traces.pop(), complete=True)
    result["summary"] = analyze(json.loads(json.dumps(result)))
    publish(path, result)
    print("schedules", result["summary"], flush=True)


def main():
    from vllm import LLM

    p = argparse.ArgumentParser(description=__doc__)
    add_evaluation(p)
    p.add_argument("--mv-gate",type=int,help="Packed DOT4 Gate/Up mode for Decode only")
    p.add_argument("--mv-o",type=int,help="Joint O encoder and DOT4 mode for Decode only")
    p.add_argument("--mv-shadow",action="store_true")
    p.add_argument("--mix-norm",action="store_true",help="Require a fresh 188-site merge comparison before timing")
    p.add_argument("--hidden-qkv",action="store_true",help="D259 shadow or verified time on the captured graph")
    p.add_argument("--wave-tail",action="store_true",help="Graph-only combined SwiGLU to expert sum")
    p.add_argument("--norm-router",action="store_true",help="Apply a fully shadow-checked post-norm router")
    p.add_argument("--router-watch",action="store_true",help="Diagnostic natural trajectories only, no timing or scoring")
    p.add_argument("--norm-shadow",action="store_true",help="Check post-norm and routing logits during the Decode audit")
    p.add_argument("--refine-v",type=int,choices=(1175,1181,1182,1184,1201,1202,1203,1204,1205))
    p.add_argument("--refine-layers",type=int,nargs="+")
    p.add_argument("--prefill-map",nargs="+",metavar="VARIANT/KEYS/LAYERS",
                   help="Disjoint per-site overrides over 1153, e.g. 1184/8192/0-1,33")
    p.add_argument("--snapshot-cohort",help="CSV of original development cases on shard 0, no holdout")
    p.add_argument("--snapshot-layers",help="Untimed physical Q/K/V and output snapshot, all or CSV")
    p.add_argument("--snapshot-case",type=int,default=-1,choices=range(-1,64))
    p.add_argument("--capture-mv", action="store_true", help="Untimed real Decode projection inputs on route trace")
    p.add_argument("--variant", type=int, required=True)
    p.add_argument("--decode-pages", help="Validated two-page Decode plan")
    p.add_argument("--page-shadow",action="store_true",help="Compare all 127x48 live Decode calls")
    p.add_argument("--decode-route", choices=("trace", "key"))
    p.add_argument("--timeline", action="store_true", help="Trace one extra fixed request after solo timings")
    from qkv_study import MODES
    p.add_argument("--qkv-layout", choices=MODES)
    p.add_argument("--o-direct",action="store_true",help="Fuse single-token quantization and O GEMV")
    p.add_argument("--o-rows",action="store_true",help="Apply verified reciprocal correction to BF16 O inputs")
    p.add_argument("--qkv-cross", action="store_true")
    p.add_argument("--down-cross", action="store_true")
    p.add_argument("--mix-cross", action="store_true")
    p.add_argument("--producer", choices=("prefill", "decode", "both"), help="Merge Norm/RoPE, Q and KV stores")
    p.add_argument("--dataflow", help="Audited fixed solo or natural profile, e.g. 1153/256/square")
    p.add_argument("--pv-cross",action="store_true",help="Crossover of matched FP16/INT8 PV and the final guarded policy")
    p.add_argument("--panel-cross",action="store_true",help="Fixed crossover with one resident panel and unchanged Decode graph")
    p.add_argument("--site-arms",nargs="+",help="Fixed crossover of 1119, 1153, matched panels and per-site rules")
    p.add_argument("--system-arms", nargs="+", help="Balanced fixed study, e.g. 1119/0 1153/0 1153/256")
    p.add_argument("--capture-experts", action="store_true", help="One untimed local MoE replay fixture")
    p.add_argument("--keys", type=int, nargs="+", choices=(8192, 16384, 24576, 32768), default=[32768])
    p.add_argument(
        "--tail",
        type=int,
        default=256,
        help="-1 BW, -2 BW wide, 0 T150, positive multiple of 128 for fixed",
    )
    p.add_argument(
        "--schedule-pair", type=int, help="Reference variant for all-four-chunks AB/BA in one engine"
    )
    p.add_argument(
        "--layer-probe",
        action="store_true",
        help="Fixed counterbalanced study of retaining frozen layers 0 and 45",
    )
    p.add_argument("--first-pair", action="store_true", help="Add AB/BA with only the first chunk switched")
    p.add_argument("--profile", action="store_true", help="After the paired fixed run, trace both arms")
    p.add_argument("--solo", action="store_true", help="Test the candidate without interleaved controls")
    args = p.parse_args()
    site_plan = None
    if args.pv_cross:
        assert not args.panel_cross
        args.panel_cross=True
    if args.panel_cross:
        assert args.prefill_map and args.dataflow and args.solo and not args.natural
        assert not any((args.site_arms,args.timeline,args.mv_shadow,args.page_shadow,args.snapshot_layers))
    if args.prefill_map:
        from prefill_rules import plan as make_sites
        assert not (args.refine_v or args.refine_layers)
        assert args.variant==1153 and args.dataflow and (args.solo or args.natural)
        site_plan, expected_sites = make_sites(args.prefill_map)
    if args.snapshot_cohort:
        assert args.snapshot_case==-1 and args.snapshot_layers
    if args.snapshot_layers:
        assert args.dataflow and args.solo and args.producer=="both" and args.decode_route=="key"
        assert not any((args.natural,args.page_shadow,args.mv_shadow,args.timeline))
    if args.timeline:
        assert args.dataflow and args.solo and not args.natural and args.decode_route != "trace"
    proof = json.loads(Path("/work/proof.json").read_bytes())
    assert proof["verified"] and args.variant in proof["args"]["variants"]
    assert args.tail == proof["args"]["tail"]
    assert {case["dtype"] for case in proof["tests"]} == {"fp16", "bf16"}
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="pv_worker.Audit",
    )
    if args.o_rows:
        assert args.producer=="both" and args.decode_pages and args.mv_gate and (not args.qkv_cross or args.qkv_layout=="dpp16")
        assert (args.page_shadow and args.mv_shadow) or not args.mv_o
        Path("o-row-plan").write_text("audit" if args.page_shadow else "normal")
    if args.qkv_layout:
        assert args.producer=="both" and args.dataflow
    if args.down_cross or args.mix_cross:
        assert not (args.mix_cross and args.down_cross)
        assert args.solo and args.prefill_map and args.dataflow in (
            ("1153/256/pack4_kn", "1153/256/pack4_kn/cd_base") if args.mix_cross
            else ("1153/256/pack4_kn/cd_base",))
        assert not any((args.panel_cross,args.qkv_cross,args.site_arms,args.timeline,
                        args.pv_cross,args.snapshot_layers,args.natural,args.page_shadow,args.mv_shadow))
    if args.qkv_cross:
        assert args.qkv_layout and not any((args.panel_cross,args.site_arms,args.timeline,
                                            args.pv_cross,args.snapshot_layers,args.natural))
    if args.producer:
        assert args.dataflow and (args.solo or args.natural)
        Path("producer-plan").write_text("/".join(filter(None,[args.producer,args.qkv_layout])))
        options.update(worker_cls="qkv_live.Worker")
    if args.decode_route:
        assert args.dataflow and (args.solo or args.natural)
        assert args.decode_route != "trace" or args.solo and not args.natural
        Path("route-plan").write_text("/".join(filter(None, [args.decode_route, args.producer, args.qkv_layout])))
        options.update(worker_cls="route_live.Worker")
    if args.capture_mv:
        assert args.decode_route=="trace" and args.producer=="both" and not args.decode_pages
        Path("gemv-capture").touch(exist_ok=False)
    if args.page_shadow:
        assert args.decode_pages and args.solo and not args.natural and not args.timeline
    if args.decode_pages:
        assert args.decode_route=="key" and args.producer=="both" and args.dataflow
        Path("pages-plan.json").write_text(json.dumps(dict(arm=args.decode_pages,trace=args.page_shadow)))
        options.update(worker_cls="page_live.Worker",worker_extension_cls="page_live.Audit")
    projections={k:m for k,m in (("gate",args.mv_gate),("o",args.mv_o)) if m is not None}
    from panel_contract import validate as validate_panel
    validate_panel(args.mv_gate, args.dataflow)
    if args.mv_shadow:
        assert projections and args.solo and not args.natural and not args.timeline
    if projections:
        assert args.decode_route=="key" and args.producer=="both"
        assert not args.page_shadow or args.mv_shadow
        Path("mv-plan.json").write_text(json.dumps(dict(modes=projections,shadow=args.mv_shadow)))
        prefix="mv_live." + ("Page" if args.decode_pages else "")
        options.update(worker_cls=prefix+"Worker",worker_extension_cls=prefix+"Audit")
    if args.hidden_qkv:
        assert not args.norm_shadow and args.decode_pages and args.mv_gate and args.prefill_map
        assert args.page_shadow==args.mv_shadow
        options.update(worker_cls="hidden_live.PageWorker",worker_extension_cls="hidden_live.PageAudit")
    if args.router_watch:
        assert args.natural and not any((args.norm_shadow,args.hidden_qkv,args.wave_tail,args.norm_router,
                                         args.mix_norm,args.mv_shadow,args.page_shadow,args.timeline))
        assert args.decode_pages and args.mv_gate==87 and args.o_rows and args.prefill_map
        options.update(worker_cls="norm_live.PageWorker",worker_extension_cls="norm_live.PageAudit")
    if args.norm_shadow:
        assert args.mv_shadow and args.page_shadow and args.prefill_map
        options.update(worker_cls="norm_live.PageWorker",worker_extension_cls="norm_live.PageAudit")
    if args.mix_norm:
        assert args.norm_router or args.wave_tail
        assert args.producer=="both" and not any((args.mix_cross,args.mv_shadow,args.page_shadow))
    if args.o_direct:
        assert args.o_rows and (args.norm_router or args.wave_tail) and not args.mv_o
        Path("o-direct-plan").write_text("direct")
    if args.norm_router or args.wave_tail:
        assert not args.norm_shadow and args.page_shadow==args.mv_shadow
        assert args.decode_pages and args.mv_gate==87 and args.prefill_map and args.o_rows
        names=[k for k,on in (("router",args.norm_router),("hidden",args.hidden_qkv),("tail",args.wave_tail)) if on]
        Path("epilogue-plan.json").write_text(json.dumps(names))
        options.update(worker_cls="decode_bridge.PageWorker",worker_extension_cls="decode_bridge.PageAudit")
    engine = LLM(**options)
    report = install(engine, True, args.natural)
    report.update(arm="pv", options=options)
    report.update(rpc(engine, "arm_pv", args.variant, sorted(set(args.keys)), args.tail))
    assert bool(args.refine_v) == bool(args.refine_layers)
    if site_plan:
        assert rpc(engine,"configure_sites",site_plan)==expected_sites
        report.update(refinement=site_plan)
        report["policy"] += "-sites-"+site_plan["sha256"][:16]
    if args.refine_v:
        assert args.variant==1153 and args.dataflow and (args.solo or args.natural)
        plan = dict(variant=args.refine_v,layers=args.refine_layers,layer_count=len(args.refine_layers))
        deployed = rpc(engine, "refine_values",plan)
        assert deployed == [args.refine_v if i in args.refine_layers else args.variant for i in range(48)]
        report.update(refinement=plan)
        report["policy"] += "-v" + str(args.refine_v) + "-layers-" + "-".join(map(str,args.refine_layers))
    print("proof", report["binary"], report["policy"], flush=True)
    assert not (args.profile and (args.natural or args.solo))
    if args.dataflow:
        from system_study import hit_proof, parse, provision, select
        assert (args.natural or args.solo) and args.keys == [8192, 16384, 24576, 32768]
        assert args.variant == parse(args.dataflow)[0] and args.tail == 256
        report["dataflow"] = args.dataflow
        report["expert_proof"] = provision()
        select(engine, args.dataflow, report["expert_proof"])
        assert rpc(engine, "select_pv", True)
        if args.producer:
            import hashlib
            from pv_common import natural_request
            assert rpc(engine, "verify_producer", True)
            if args.mix_norm:
                assert rpc(engine, "select_mix_norm", "shadow") == "shadow"
            if args.natural:
                row, _ = natural_request(engine, sampler(True), inputs()[0])
            else:
                row = sample_request(engine, inputs()[0], sampler(), -3)
            assert row["audit"]["graph_replays"] == 127
            assert row["audit"]["producer"]["method"]==(args.qkv_layout or "round")
            hit_proof(row["audit"], args.dataflow, report["expert_proof"])
            assert row["audit"]["pv"].get("refinement") == report.get("refinement")
            evidence = rpc(engine, "verify_producer", False)
            if args.mix_norm:
                report["mix_reference"] = row["audit"]["mix_norm"]
                assert report["mix_reference"]["changes"] == [0,0,0]
                assert rpc(engine,"select_mix_norm","rowparity") == "rowparity"
            if args.o_rows:
                out_check=row["audit"]["producer"]["out_rows"]
                assert out_check["checked"] and out_check["shadow"]==args.page_shadow
                evidence["out_rows"]=out_check
            publish(Path("joint.json"), evidence)
            report["producer_check"] = dict(sha256=hashlib.sha256(Path("joint.json").read_bytes()).hexdigest(),
                                            **row["audit"]["producer"])
            print("producer proof", report["producer_check"], flush=True)
        if args.decode_route == "trace":
            if not args.producer:
                row = sample_request(engine, inputs()[0], sampler(), -3)
            assert row["audit"]["graph_replays"] == 127
            result = rpc(engine, "verify_route")
            result.update(variant=args.variant, dataflow=args.dataflow, replays=127, attention=report["binary"],
                          calls=row["audit"]["decode_route"]["captured"])
            print("route replay", result, flush=True)
            publish(Path("route-audit.json"), result)
            assert result["verified"]
            if args.capture_mv:
                data=rpc(engine,"capture_projection_inputs")
                data.update(replays=127,attention=report["binary"],dataflow=args.dataflow,
                            bus=result["bus"],variant=args.variant)
                publish(Path("gemv-input/inputs.json"),data)
            return
        if args.decode_route:
            report["route"] = json.loads(Path("route-proof.json").read_bytes())
        if args.page_shadow:
            result = rpc(engine,"page_audit")
            result.update(attention=report["binary"],variant=args.variant,dataflow=args.dataflow,
                          replays=row["audit"]["graph_replays"],route=report["route"]["binary"])
            assert row["audit"]["decode_pages"]["shadow"]
            print("pages checked",result,flush=True)
            publish(Path("page-audit.json"),result)
            assert result["verified"]
            # A single resident panel layout requires the new Gate on
            # both sides. Both shadow paths can share the same 127 steps.
            if not args.mv_shadow:
                return
            report["page_proof"]=result
        if args.decode_pages and not args.page_shadow:
            report["page_proof"] = json.loads(Path("page-checked.json").read_bytes())
            assert report["page_proof"]["variant"] == args.variant
            assert report["page_proof"]["dataflow"] == args.dataflow
            assert report["page_proof"]["route"] == report["route"]["binary"]
        if args.mv_shadow:
            result=rpc(engine,"projection_audit")
            assert row["audit"]["decode_mv"]["shadow"]
            if args.page_shadow:
                assert report["page_proof"]["rows"]==result["steps"]==48*127
                assert report["page_proof"]["bus"]==result["bus"]
                assert row["audit"]["graph_replays"]==127
                result["page_library"]=report["page_proof"]["library"]
                result["page_choice"]=report["page_proof"]["choice"]
            result.update(attention=report["binary"],variant=args.variant,dataflow=args.dataflow,
                          replays=row["audit"]["graph_replays"],route=report["route"]["binary"])
            if args.o_rows:
                result["out_rows"]=out_check
            if args.hidden_qkv:
                check=rpc(engine,"audit_hidden_qkv")
                assert check["rows"]==47*127 and check["layers"]==list(range(1,48))
                result["hidden_qkv"]=check
                result["verified"] &= check["verified"]
                print("Residual to QKV",check["changes"],check["different_rows"],flush=True)
            if args.wave_tail:
                tail=rpc(engine,"audit_wave_tail")
                assert tail["rows"]==6096 and tail["calls"]==48
                result["wave_tail"]=tail
                result["verified"] &= tail["verified"]
                print("Expert tail changes",tail["changes"],"worst L2",tail["worst_l2"],flush=True)
            if args.norm_shadow or args.norm_router:
                temp=rpc(engine,"audit_norm_route")
                assert temp["rows"]==result["steps"]==6096
                temp.update(bus=result["bus"],attention=report["binary"],dataflow=args.dataflow,
                            sites=row["audit"]["pv"].get("refinement"))
                publish(Path("norm-live.json"),temp)
                if args.norm_router:
                    result["norm_router"]=temp
                    result["verified"] &= (temp["checked"] and temp["changed_outputs"]==[0]*4 and
                        temp["rank_order"]==temp["selected_logit_changes"]==temp["weight_changes"]==0 and
                        temp["max_row_l2"]<.01)
                print("Norm Router comparison",{k:v for k,v in temp.items() if k not in
                      ("layers","binary","changes_by_layer","sites")},flush=True)
            publish(Path("mv-audit.json"),result)
            print("GEMV shadow",result,flush=True)
            assert result["verified"]
            return
        if projections:
            check=report["mv_proof"]=json.loads(Path("mv-checked.json").read_bytes())
            if args.wave_tail:
                tail=check["wave_tail"]
                live=row["audit"]["wave_tail"]
                assert tail["verified"] and not live["shadow"]
                assert all(live[k]==tail[k] for k in ("mode","tree","calls","library"))
                report["wave_tail"]=live
            if args.norm_router:
                norm=check["norm_router"]
                live=row["audit"]["norm_router"]
                assert not live["shadow"] and live["binary"]==norm["binary"] and live["layers"]==norm["layers"]
                report["norm_router"]=live
            if args.hidden_qkv:
                live=row["audit"]["hidden_qkv"]
                hidden=check["hidden_qkv"]
                assert hidden["shadow"] and not live["shadow"] and hidden["verified"]
                assert all(live[k]==hidden[k] for k in ("compiled","layers","mode"))
                report["hidden_qkv"]=live
            if args.o_rows:
                from o_contract import validate
                validate(out_check,check["out_rows"])
            assert check["variant"]==args.variant and check["dataflow"]==args.dataflow
            assert check["route"]==report["route"]["binary"] and check["attention"]==report["binary"]
            if args.mv_gate and args.mv_gate>=40 and args.decode_pages:
                assert check["page_library"]==report["page_proof"]["library"]
                assert check["page_choice"]==report["page_proof"]["choice"]
                assert report["page_proof"]["dataflow"]==args.dataflow
        if args.router_watch:
            from router_watch import run as watch
            watch(engine, report, args)
            return
        if args.down_cross or args.mix_cross:
            import down_study
            down_study.run(engine, report, args)
            return
        if args.qkv_cross:
            import qkv_study
            qkv_study.run(engine,report,args)
            return
        if args.panel_cross:
            import panel_study
            panel_study.run(engine,report,proof,args)
            return
        if args.site_arms:
            import site_study
            site_study.run(engine,report,proof,args)
            return
        if args.snapshot_layers:
            from live_reference import run as live_snapshot
            live_snapshot(engine,report,args)
            return
        measure(engine, report, args)
        for item in report["warmup"] + report["samples"]:
            hit_proof(item["audit"], args.dataflow, report["expert_proof"])
            from system_study import mix_stamp
            mix_stamp(report, item["audit"])
            assert item["audit"]["pv"].get("refinement")==report.get("refinement")
            if projections:
                assert item["audit"]["decode_mv"]==report["capture"]["projection_capture"]
        if args.timeline:
            assert not rpc(engine, "select_pv", False)
            assert rpc(engine, "restore_trace_annotations")["enabled"]
            assert rpc(engine, "select_pv", True)
            assert rpc(engine, "start_native_profile", "/work/solo.trace.json") == 0
            try:
                y = sample_request(engine, inputs()[0], sampler(), -4)
            finally:
                assert engine.collective_rpc("stop_native_profile", timeout=360) == [0]
            hit_proof(y["audit"], args.dataflow, report["expert_proof"])
            assert y["audit"]["graph_replays"] == 127 and y["audit"]["pv"]["calls"] == 192
            publish(Path("profiled.json"), dict(profiled=y, binary=report["binary"], median=report["median"]))
        return
    if args.system_arms:
        from system_study import run
        run(engine, report, proof, args)
        return
    if args.capture_experts:
        assert not any((args.natural, args.profile, args.layer_probe, args.schedule_pair))
        assert args.variant == 1119 and args.keys == [8192, 16384, 24576, 32768]
        assert all((t["accuracy"]["1119"]["same_l2"] < .01) for t in proof["tests"])
        assert rpc(engine, "select_pv", True)
        assert rpc(engine, "capture_experts", True)
        y = sample_request(engine, inputs()[0], sampler(), 0)
        assert y["audit"]["graph_replays"] == 127 and y["audit"]["pv"]["calls"] == 192
        records = rpc(engine, "capture_experts", False)
        publish(Path("moe-input/index.json"), dict(records=records, binary=report["binary"],
                                                  policy=report["policy"], graph_replays=127))
        return
    if args.layer_probe:
        from layer_study import measure as probe

        probe(engine, report, proof, args)
        return
    if args.schedule_pair is not None:
        schedule_pair(engine, report, proof, args)
        return
    if args.first_pair:
        assert (
            not args.natural
            and not args.solo
            and len(report["coverage"]["8192"]) == len(first_layers(args.variant))
        )
        front_pair(engine, report, args.rounds)
    if args.natural or args.solo:
        assert rpc(engine, "select_pv", True)
        measure(engine, report, args)
    else:
        pair(engine, report, args.rounds)
        if args.profile:
            profile_pair(engine, report)


if __name__ == "__main__":
    main()
