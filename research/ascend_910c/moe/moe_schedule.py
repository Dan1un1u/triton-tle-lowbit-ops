"""Untimed checks, profiling and uninstrumented same-process MoE crossovers."""
import hashlib
import json
from pathlib import Path

from bench_profile_32k import collect

HERE = Path(__file__).resolve().parent


def run(call, engine, report, save, set_prompt=None, generated=None):
    plan = json.loads((HERE / "moe_plan.json").read_text())
    pin = hashlib.sha256((HERE / "moe_plan.json").read_bytes()).hexdigest()
    report["moe_plan"] = plan
    candidate = plan["candidate"]
    arms = ["base"] + ([candidate] if candidate != "base" else [])
    if plan.get("graph"):
        assert report.pop("decode_graph_for_both_arms")=="down"
        report["moe_graphs"]={"base":"down",candidate:"moe_link" if plan.get("decode_link") else "moe"}
    if plan.get("transport_panel"):
        import moe_contrast
        arms.extend(moe_contrast.EXTRA)
        if plan.get("graph"):
            report["moe_graphs"].update(dict.fromkeys(moe_contrast.EXTRA,"moe"))
    if plan.get("down_pairs"):
        arms.append("parent")
        if plan.get("graph"):
            report["moe_graphs"]["parent"]=(report["moe_graphs"][candidate]
                                             if plan.get("comparison")=="policy_only" and
                                                not plan.get("parent_graph") else "moe")
    if plan.get("activation_pairs"):
        arms.append("previous")
        if plan.get("graph"):
            report["moe_graphs"]["previous"]="moe"
    assert report["physical_board"] == plan["board"]
    assert report["physical_devices"] == plan["devices"]

    def request(arm, stage, audit=False, free=False, probe="off"):
        row = call("guard", f"pv-guard-{arm}-{stage}", audit=audit, free=free,
                   choice=arm, probe=probe)
        ranks = row["pv_workers"]
        assert [p["rank"] for p in ranks] == [0, 1]
        assert row["host_proof"] == [[0, 127, 127], [1, 127, 127]]
        for p in ranks:
            evidence = p["moe"]
            assert evidence["choice"] == arm and evidence["rank"] == p["rank"]
            assert evidence["loaded"]["plan"] == pin
            if plan.get("graph"):
                g=evidence["actual"]["graph"]
                assert g["tag"]==report["moe_graphs"][arm]
                if arm!="base":
                    options=plan.get("parent_graph",plan["graph"]) if arm=="parent" else plan["graph"]
                    assert g["proof"]["options"]==options
            assert sum(h == plan["attention"] for _, _, h in p["hits"]) == 108
            assert evidence["loaded"]["down"] == p["reduction"]["binary"]
            assert evidence["loaded"]["vector"] == p["arithmetic"]["binary"]
        return row

    report["checks_moe"] = {key: request(key, "audit", audit=True,
                                              probe="off" if key=="base" else "audit") for key in arms}
    save()
    if plan.get("capture_norm"):
        report["norm_moe"]=request("base","norm",probe="norm")
        save()
    report["warmups"] = []
    for i in range(plan["warmups"]):
        for key in (arms if i % 2 == 0 else arms[::-1]):
            report["warmups"].append(request(key, f"warm{i}"))
    save()
    if plan["mode"] == "survey":
        report["capture_moe"] = request("base", "capture", probe="capture")
        save()
    if plan["mode"] in ("trace", "survey"):
        def capture(label, instrument_lanes=False):
            assert not instrument_lanes
            obj = request(candidate, label)
            report["trace_witness"] = obj
            return obj

        report["device_trace"] = collect(engine, capture, True)
    elif plan["mode"] == "capture":
        report["capture_moe"] = request("base", "capture", probe="capture")
    elif plan["mode"] == "decode":
        report["decode_capture"] = request(candidate, "decode", probe="decode")
        if plan.get("panel"):
            from moe_panel import prompts,token_hash
            rows=report["additional_decode"]=[]
            for i,(domain,key,tokens) in enumerate(prompts(plan["panel"]),1):
                set_prompt(tokens)
                row=request(candidate,f"capture-{i}",free=True,probe="decode")
                assert len(generated())==128 and token_hash(generated())==row["output_token_sha256"]
                rows.append({"domain":domain,"key":key,"row":row})
                save()
    elif plan["mode"] == "audit":
        report["audit_moe"] = request(candidate, "per-layer", probe="audit")
    elif plan["mode"] == "panel":
        import moe_panel
        evaluate=moe_contrast.run if plan.get("transport_panel") else moe_panel.fusion
        report["evaluation"] = evaluate(candidate, plan, request, set_prompt, generated)
    elif plan["mode"] == "pair":
        if candidate=="base":
            raise ValueError("pick a distinct candidate")
        for key, count in (("samples", plan["rounds"]), ("down_samples",plan.get("down_pairs",0)),
                           ("activation_samples",plan.get("activation_pairs",0)),
                           ("free_output", plan["natural"])):
            if key in ("down_samples","activation_samples") and not count:
                continue
            reference = {"down_samples":"parent","activation_samples":"previous"}.get(key,"base")
            pair_arms = [reference, candidate]
            report[key] = []
            for i in range(count):
                order = pair_arms if i % 2 == 0 else pair_arms[::-1]
                pair = {"order": order}
                for arm in order:
                    pair[arm] = request(arm, f"{key}{i}", free=key == "free_output")
                pair["token_equal"] = pair[reference]["output_token_sha256"] == pair[candidate]["output_token_sha256"]
                report[key].append(pair)
                print("MOE_PAIR", key, i, [round(pair[k]["prefill_s"]*1e3, 2) for k in pair_arms],
                      pair["token_equal"], flush=True)
                save()
    else:
        raise ValueError(plan["mode"])
    if plan.get("link_windows"):
        import moe_windows
        report["link_windows"]=moe_windows.measure(engine,plan,request)
        save()
    if plan.get("decode_link"):
        report["link_close"]=sorted(engine.collective_rpc("flagos_release_moe_link",timeout=90),
                                    key=lambda x:x["rank"])
    if plan.get("tp_x4"):
        # Only on normal completion. A failed worker cannot be relied on to
        # join a second collective. Aborted jobs use isolated process teardown.
        report["peer_close"]=sorted(engine.collective_rpc("flagos_release_moe_x4",timeout=90),
                                    key=lambda x:x["rank"])
    save()
