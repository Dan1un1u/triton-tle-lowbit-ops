"""Fail-closed offline checks for BW1000 follow-up evidence. Python >=3.10, no accelerator."""

import hashlib
import json
import math
import re
import statistics
from pathlib import Path

from schedule_audit import analyze


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_graph_capture(snapshot, solo):
    """Require the timed fused path itself, including all per-layer handoffs."""
    assert snapshot["board"]==solo["dispatch"]["pci_bus_id"]
    for k in ("stage","binary","dataflow"):
        assert snapshot[k]==solo[k],k
    a=snapshot["audit"]
    b=solo["samples"][0]["audit"]
    for k in ("decode_mv","decode_pages","decode_route","hidden_qkv","wave_tail",
              "norm_router","producer","expert_next","mixer","mix_norm",
              "feature_dispatch","attention_kv_lengths","graph_replays"):
        assert a.get(k)==b.get(k),k
    for k in ("calls","refinement","effective","variant","by_keys"):
        assert a["pv"][k]==b["pv"][k],k
    assert any(key in a for key in ("wave_tail","norm_router","hidden_qkv"))


def attention_binary(records):
    """down_tail.so is a separate Decode library from the Attention object."""
    if "tail_isa" in records:
        tail = records["tail_isa"]["binary"]
        assert re.fullmatch("[a-f0-9]{64}", tail) and tail == records["wave_tail"]["library"]
    values = {v["binary"] for k, v in records.items()
              if k != "tail_isa" and isinstance(v, dict)
              and v.get("binary") and isinstance(v["binary"], str)}
    assert len(values) <= 1, "Attention binary mismatch"
    return next(iter(values), None)


def check(directory):
    m = json.loads((directory / "manifest.json").read_bytes())
    assert re.fullmatch("[0-9a-f]{40}", m["source"])
    bus = int(m["board"].split(":")[1], 16)
    records = {}
    for name, digest in m["files"].items():
        assert re.fullmatch(r"[a-z0-9_-]+\.json", name)
        path = directory / name
        assert sha(path) == digest, path
        records[path.stem] = json.loads(path.read_bytes())
    assert records
    if "o_direct" in records:
        trial=records["o_direct"]
        assert trial["complete"] and len(set(trial["layers"]))==8 and m["notes"]["diagnostic"]
        assert trial["timing"]["graph_replay_verified"]
        assert trial["config"]==dict(block_n=16,word_tile=256,num_warps=8)
        assert trial["modes"]["split"] is None
        for key,mode in trial["modes"].items():
            if mode:
                assert trial["binary_by_mode"][key]["hash"]
            assert len(trial["timing"]["samples_us"][key])==53
            assert len(trial["changes"][key])==4
            if key=="split":
                assert trial["changes"][key]==[0]*4
    if "router_watch" in records:
        from router_watch import validate as verify_watch
        report=records["router_watch"]
        verify_watch(report)
        assert m["notes"]["diagnostic"] and report["board"]==bus
    if "tail_reject" in records:
        a = records["tail_reject"]
        w = a["wave_tail"]
        assert m["notes"]["diagnostic"] and not a["verified"] and not w["verified"]
        assert w["shadow"] and w["calls"]==48 and w["mode"]==m["notes"]["mode"]
        assert a["bus"]==bus and w["rows"]==a["steps"]==6096 and a["replays"]==127
        assert w["library"]==records["tail_replay"]["library"]
        assert a["page_library"]==records["shadow_page"]["library"]
        assert records["shadow_page"]["verified"] and any(w["changes"][:3])
        assert w["changes"][3:]==[0]*3 and len(w["rows_by_layer"])==48
    if "page_merge" in records:
        a=records["page_merge"]
        assert a["bus"]==bus and a["complete"] and a["diagnostic"] and a["mode"]==43
        assert a["layers"]==[0,1,23,47] and a["lengths"]==[32769,32831,32833,32895]
        assert a["real_prefix"] and a["replayed_suffix"]
        for tag in a["plans"]:
            row=a["random"][tag]
            assert row["binary"]==a["logical"][tag]["binary"]
            for key in ("logical","random"):
                t=a[key][tag]
                assert len(t["different"])==len(t["reference"])==len(t["delta"])==4
                assert all(0<=v<.01 for v in t["reference"]+t["delta"])
            for key in ("merge","random_full","logical_full"):
                timing=a[key]
                assert timing["graph_replay_verified"] and timing["graph_batch"]>=6
                samples=timing["samples_us"][tag]
                assert len(samples)>=39 and min(samples)>0
                assert __import__("statistics").median(samples)==timing["median_us"][tag]
    if "rejected" in records:
        reject = records["rejected"]
        assert m["notes"]["rc"] != 0 and m["notes"]["research_only"]
        assert not reject["verified"] and reject["binary"] == records["linked"]["binary"]
        assert any("rejected" in row for t in reject["tests"] for row in t["time"]["variants"].values())
    if "repeated" in records:
        repeated=records["repeated"]
        assert not repeated["verified"] and m["notes"]["research_only"]
        origin=directory.parent/m["notes"]["compiled"]
        library=json.loads((origin/"linked.json").read_bytes())
        assert repeated["binary"]==library["binary"]
        assert {t["dtype"] for t in repeated["tests"]}=={"fp16","bf16"}
        for t in repeated["tests"]:
            assert set(map(int,t["repeat"]))==set(repeated["args"]["variants"])
            for arm,rows in t["repeat"].items():
                assert [r["phase"] for r in rows]==["full-ready"]+["repeated-ready","repeated-full"]*3
                for r in rows:
                    assert len(r["columns"])==128 and sum(r["columns"])==r["unequal"]
                    assert len(r["by_group"])==32 and sum(r["by_group"])==sum(r["parity"])
                    if arm=="1246":
                        assert r["unequal"]==r["nonfinite"]==0
    if m.get("notes", {}).get("source_cases"):
        # Same twelve real cache states, no dependence on numerical paths in other arms.
        cases = (2, 5, 9, 17, 23, 29, 34, 40, 45, 50, 56, 62)
        assert set(records) == {"case" + str(n) for n in cases}
        stages = [(k, v) for k in (24576, 32768) for v in (1246, 1184, 1213, 1215, 1153)]
        for case, x in records.items():
            origin = directory.parent / (m["notes"]["source_cases"] + case)
            assert x["complete"] and x["numerical_only"] and x["query_set"]["direction"]
            assert x["snapshot"] == sha(origin / "live.json")
            assert [(t["keys"], t["variant"]) for t in x["tests"]] == stages
            for t in x["tests"]:
                assert t["layer"] == 43 and t["gain"] == 1.0
                vectors = [t["direction"][k] for k in ("score", "pv", "cross", "total")]
                assert all(len(v) == 32 for v in vectors)
                for score, pv, cross, total in zip(*vectors):
                    assert min(score, pv, total) >= 0
                    assert abs(score**2 + pv**2 + cross - total**2) < 1e-9
    if records.get("control", {}).get("query_set", {}).get("sharing"):
        control = records["control"]
        assert control["complete"] and control["numerical_only"]
        origin = directory.parent / m["notes"]["snapshot"]
        assert control["snapshot"] == sha(origin / "live.json")
        original = json.loads((origin / "checked.json").read_bytes())
        assert original["verified"] and original["complete"]
        table = {(x["layer"], x["keys"]): x["variant"] for x in original["tests"]}
        layers = control["query_set"]["layers"]
        assert [t["layer"] for t in control["tests"]] == layers
        assert len(set(layers)) == len(layers) > 0
        for t in control["tests"]:
            assert t["keys"] == 32768 and t["variant"] == table[t["layer"], t["keys"]] == 1246
            details = t["causes"]
            assert details["sampling"] == "7::16"
            assert 0 <= details["same_exponent"] <= details["pairs"] and details["pairs"] > 0
            schemes = details["schemes"]
            assert len(schemes) == 14 and max(schemes["max1_delta"]["head"]) < .0002
            for record in schemes.values():
                assert len(record["head"]) == 32 and all(0 <= v < float("inf") for v in record["head"])
                assert 0 <= record["l2"] < float("inf")
    binary, stage = attention_binary(records), None
    for key, obj in records.items():
        if not isinstance(obj, dict):
            continue
        if isinstance(obj.get("stage"), str) and len(obj["stage"]) == 64:
            stage = stage or obj["stage"]
            assert obj["stage"] == stage, (directory, key)
    for key in ("tail", "both", "real"):
        if key not in records:
            continue
        op = records[key]
        assert op["verified"] and op["args"]["verify"] and op["args"]["tail"] == 256
        ids = list(map(str, op["args"]["variants"]))
        expected = {(n, dt, l) for n in op["args"]["keys"] for dt in op["args"]["dtypes"]
                    for l in op["args"]["layers"]}
        assert len(expected) == len(op["tests"])
        for t in op["tests"]:
            expected.remove((t["keys"], t["dtype"], t["layer"]))
            for v in ids:
                a = t["accuracy"][v]
                assert a["elements"] == 8192 * 32 * 128 and a["full_matches_ready"]
                assert math.isfinite(a["same_l2"]) and 0 <= a["same_l2"] < 0.01
                assert math.isfinite(a["pv_only_l2"]) and a["pv_only_l2"] >= 0
                if t.get("time"):
                    assert t["time"]["median_us"][f"pv{v}_full"] > 0
    if "expert_pmc" in records:
        from pmc import METRICS
        r=records["expert_pmc"]
        assert r["complete"] and r["bus"]==bus and r["case"] in (0,1,2,3)
        assert set(r["metrics"])==set(METRICS)
        assert len({k["name"] for k in r["kernels"]})==len(r["kernels"])>=4
        outputs={}
        for item in r["kernels"]:
            name=item["name"]
            method="down" if name.startswith("form") else "gate"
            other=directory.parent/m["notes"][method]
            assert json.loads((other/"manifest.json").read_bytes())["board"]==m["board"]
            traces=json.loads((other/"moe.json").read_bytes())
            assert traces["complete"] and traces["correct"][name+"_mix"]
            assert item["code"]==traces["tests"][r["case"]]["kernels"][name]
            assert re.fullmatch(r"[0-9a-f]{64}",item["result"])
            assert outputs.setdefault(method,item["result"])==item["result"]
            for group,keys in METRICS.items():
                vals=r["metrics"][group][name]
                assert len(vals)==6
                for v in vals:
                    assert set(v)==set(keys.split()) and all(math.isfinite(t) and t>=0 for t in v.values())
                    if "SQ_WAVES" in v:
                        assert v["SQ_WAVES"]==item["grid"]*item["threads"]//64
    if "events" in records:
        counters = records["events"]
        assert counters["metrics"].keys() == counters["symbols"].keys()
        for measurements in counters["metrics"].values():
            assert "SQ_WAVES" in measurements and measurements["SQ_WAVES"]["minimum"] > 0
            for v in measurements.values():
                assert 0 <= v["minimum"] <= v["median"] <= v["maximum"] < math.inf
    if directory.name=="a253r":
        r=records["both"]
        assert r["verified"] and len(r["tests"])==8
        for t in r["tests"]:
            assert len(t["time"]["samples_us"]["pv1215_full"])==25
            for before,after in ((1213,1304),(1215,1301),(1215,1302),(1300,1303)):
                assert t["accuracy"][str(before)]==t["accuracy"][str(after)]
        bodies=[v for k,v in records["linked"]["kernels"].items() if "Li1190048768ELi0" in k]
        assert len(bodies)==3 and all(not k["private_segment_fixed_size"] for k in bodies)
        assert all(k["inner"]["histogram"]["v_mmac_i32_16x16x32_i8"]==128 for k in bodies)
    if directory.name == "s230repeat":
        from flow_report import summarize
        chart=summarize(directory.parent)
        assert set(chart["ms"])=={"plain","rows","stagger","fixed","repeat"}
    if "norm_probe" in records:
        q=records["norm_probe"]
        assert q["complete"] and q["simulated"] and [t["rows"] for t in q["tests"]]==[1,8192]
        for t in q["tests"]:
            assert t["timing"]["graph_replay_verified"]
            assert set(t["stats"])==set(t["isa"])==set(t["timing"]["samples_us"])
            for arm in ("base","bits","early","both"):
                assert t["stats"][arm]["changed"]==[0]*4
                assert len(t["timing"]["samples_us"][arm])==44
    if "wave_tail" in records:
        t=records["wave_tail"]
        assert t["library"]==records["tail_isa"]["binary"] and t["complete"]
        assert t["probe"]["rounds"]==128 and t["tree"]==2
        assert t["probe"]["changed"][t["tree"]]==0 and t["probe"]["changed"].count(0)==1
        assert t["layers"]==[0,12,24,47] and t["timing"]["graph_replay_verified"]
        for k,rows in t["tests"].items():
            assert len(rows)==4 and len(t["timing"]["samples_us"][k])==65
            assert t["timing"]["median_us"][k]==statistics.median(t["timing"]["samples_us"][k])
            for trial in rows:
                assert trial["changed"]==[0,0,0] and trial["timed"]==0
                assert all(0<=v<.01 for v in [trial["timed_l2"],*trial["l2"]])
        if "stress" in t:
            assert t["stress"]["rows"]==8192 and t["stress"]["mode"]==24
            assert t["stress"]["changed"][-1]==0
        if "math_stress" in t:
            assert t["stress"]==t["math_stress"]["24"]
            for mode,s in t["math_stress"].items():
                assert mode==str(s["mode"]) and mode in t["tests"] and s["rows"]==8192
                assert len(s["changed"])==4 and min(s["changed"])>=0 and s["changed"][-1]==0
                assert len(s["worst_l2"])==3 and min(s["worst_l2"])>=0 and max(s["worst_l2"])<.01
            for mode in ("26","27","29","30","31"):
                if mode in t["math_stress"]:
                    assert t["math_stress"][mode]["changed"]==[0,0,0,0]
            grid=t["activation"]
            assert grid["elements"]==4391168 and grid["up_significands"]==grid["gate_magnitude_max"]==128
            for mode,v in grid["results"].items():
                assert 0<=v["nonzero_codes"]<=v["count"]<=grid["elements"]
                if mode in ("3","5","6","7"):
                    assert v["max_delta"]==0 and v["count"]==0
    if "moe_groups" in records:
        data = records["moe_groups"]
        assert data["complete"] and m["notes"]["diagnostic"]
        assert [u["site"] for u in data["tests"]]==[0,60,120,191]
        modes={"row","group64","group128"}
        for u in data["tests"]:
            assert u["rows"]==65536 and set(u["measure"])==modes
            for name,detail in u["measure"].items():
                assert set(detail["check"])=={"codes","scale","active","down","output"}
                assert all(0<=t<.01 for t in detail["check"].values())
                assert 0<=detail["code_delta"]<=65536*768
                assert all(math.isfinite(detail[x]) and detail[x]>=0
                           for x in ("versus_row","versus_product_bf16"))
                if name=="row":
                    assert detail["versus_row"]==0.
                else:
                    assert set(detail["compiler"])=={"gate","down"}
                for c in detail["compiler"].values():
                    assert re.fullmatch("[0-9a-f]{64}",c["sha256"])
                    assert any("mmac_i32" in op and "i8" in op and n>0 for op,n in c["static"].items())
            for phase in ("producer","consumer","full"):
                t=u[phase]
                assert t["graph_replay_verified"] and t["graph_batch"]==2
                assert set(t["samples_us"])==set(t["median_us"])==modes
                for k,items in t["samples_us"].items():
                    assert len(items)==29 and min(items)>0 and statistics.median(items)==t["median_us"][k]
    if "mix_norm" in records:
        q=records["mix_norm"]
        assert q["complete"] and [v["site"] for v in q["tests"]]==[0,60,120,191]
        for r in q["tests"]:
            assert r["diagnostic_residual"] and r["layer"]==r["site"]%48
            assert r["values"]==8192*2048
            for k in ("end","full"):
                t=r[k]["timing"]
                assert t["graph_replay_verified"] and t["graph_batch"]==(2 if k=="full" else 5)
                assert set(r[k]["checks"])==set(t["samples_us"])==set(t["median_us"])
                assert {"lean","split","full4","full8","half4"}<=set(t["samples_us"])
                for name,tests in r[k]["checks"].items():
                    vals=t["samples_us"][name]
                    assert len(vals)==23 and min(vals)>0 and t["median_us"][name]==statistics.median(vals)
                    assert len(tests["changed"])==3 and min(tests["changed"])>=0
                    assert len(tests["l2"])==4 and all(math.isfinite(v) and v>=0 for v in tests["l2"])
                    if name in ("lean","split"):
                        assert tests["changed"]==[0]*3 and max(tests["l2"])<.01
                    assert re.fullmatch("[0-9a-f]{64}",r["compiled"][name]["sha256"])
    if "expert_tail" in records:
        q=records["expert_tail"]
        assert q["complete"] and q["layers"]==[0,12,24,47] and q["timing"]["graph_replay_verified"]
        assert set(q["methods"])==set(q["isa"])==set(q["tests"])
        for label,arm in q["tests"].items():
            assert len(arm)==4 and len(q["timing"]["samples_us"][label])==51
            for x in arm:
                assert len(x["changed"])==3 and x["changed"][1:]==[0,0]
                assert x["timed"]==x["changed"][0] and max(x["l2"]+[x["timed_l2"]])<.01
    if "norm_qkv" in records:
        q=records["norm_qkv"]
        assert q["complete"] and q["residual_source"]=="synthetic" and q["timing"]["graph_replay_verified"]
        assert set(q["stats"])=={"base","v16","early16","flat16","early8"} and len(q["layers"])==8
        for label,arm in q["stats"].items():
            assert arm["checked"]==[0]*4 and arm["timed"]==0
            t=q["timing"]["samples_us"][label]
            assert len(t)==50 and min(t)>0 and arm["us"]==statistics.median(t)/len(q["layers"])
            if label!="base":
                assert re.fullmatch(r"[a-f0-9]{64}",q["isa"][label]["hash"])
    if "replay_sites" in records:
        q=records["replay_sites"]
        assert q["complete"] and q["layers"]==[43] and q["keys"]==[24576,32768]
        op=directory.parent/"b257"
        assert m["board"]==json.loads((op/"manifest.json").read_bytes())["board"]
        proof=json.loads((op/"both.json").read_bytes())
        assert all(proof[k]==q[k] for k in ("binary","stage")) and proof["verified"]
        assert set(q["variants"])<=set(proof["args"]["variants"])
        assert len({t["prompt_digest"] for t in q["cases"]})==len(q["cases"])
        expected={-1} if directory.name=="b260" else {2,5,9,17,23,29,34,40,45,50,56,62}
        assert {t["case"] for t in q["cases"]}==expected
        for case in q["cases"]:
            src="s241live" if case["case"]==-1 else "s241case"+str(case["case"])
            proof=directory.parent/src/"live.json"
            assert sha(proof)==case["snapshot"]
            captured=json.loads(proof.read_bytes())
            assert case["source_binary"]==captured["binary"] and captured["prompt_digest"]==case["prompt_digest"]
            trace={t["keys"]:t for t in captured["records"] if t["layer"]==43}
            assert [row["keys"] for row in case["rows"]]==q["keys"]
            for row in case["rows"]:
                h=trace[row["keys"]]
                assert row["layer"]==43 and row["original"]==h["variant"]==1215
                assert [x["variant"] for x in row["tests"]]==q["variants"]
                ref=row["tests"][0]
                assert ref["equal"] and ref["flags"]==h["flags"] and ref["shift"]==h["shift"]
                for x in row["tests"]:
                    assert x["elements"]==8192*32*128 and x["same_l2"]<.01
                    for key in ("same_l2","pv_l2","actual_l2"):
                        assert len(x["head_"+key])==32
                        assert all(0<=i<float("inf") for i in [x[key],*x["head_"+key]])
    if "key_range" in records:
        q=records["key_range"]
        assert q["complete"] and q["algorithm_only"] and q["keys"]==32768
        live=directory.parent/"s241live"/"live.json"
        assert sha(live)==q["snapshot"] and json.loads(live.read_bytes())["binary"]==q["source_binary"]
        assert (q["sampled"],q["stride"],q["start"])==(64,128,63)
        assert [r["layer"] for r in q["rows"]]==list(range(48))
        for row in q["rows"]:
            assert set(row["metrics"])=={f"{t}{n}" for t in ("max","least") for n in (4,16,128)}
            for r in row["metrics"].values():
                assert len(r["heads"])==32 and all(0<=x<float("inf") for x in r["heads"]+[r["full"]])
    if "norm_live" in records:
        q=records["norm_live"]
        assert q["checked"] and q["rows"]==6096 and q["replays"]==127 and q["bus"]==bus
        assert q["layers"]==list(range(48)) and q["elements"]==6096*128
        assert q["logits_changed"]==sum(q["changes_by_layer"])
        assert len(q["changed_outputs"])==4 and len(q["changes_by_layer"])==48
        assert 0<=q["membership"]<=q["rank_order"]<=q["any_change"]<=6096
        assert all(0<=q[k]<float("inf") for k in ("weight_l2","logits_l2","max_row_l2"))
        base=directory.parent/m["notes"]["attention"]
        assert q["attention"]==json.loads((base/"both.json").read_bytes())["binary"]
    if "norm_router" in records:
        q=records["norm_router"]
        assert q["complete"] and q["simulated"] and q["timing"]["graph_replay_verified"]
        assert set(q["stats"])=={"base","single","two","overlap"}
        for label,arm in q["stats"].items():
            assert arm["changed"][:4]==[0]*4 and arm["l2"] < .01
            assert len(q["timing"]["samples_us"][label])==52
        assert q["stress"]["samples"]==4096 and q["stress"]["changed"]>0
    if directory.name == "s251":
        recipes = [1246, 1215, 1213, 1184, 1153]
        assert m["notes"]["guarded"] == recipes
        expected_flags = [0, 8192, 8192, 8192, 8192, 4, 8192, 0, 2048, 1024, 0, 0, 0]
        tests = ("original uniform_underflow uniform_overflow missing_interior_page "
                 "interior_peak one_wave_per_head no_readable_pages visible_step_in_history "
                 "unseen_step_at_0 unseen_step_at_4096 moderate_step_at_0 moderate_step_at_4096 restored").split()
        for v in recipes:
            trace = records["guard" + str(v)]
            assert trace["variant"] == v
            for proof_name in (m["notes"]["proofs"], "s241"):
                ref = json.loads((directory.parent / proof_name / "both.json").read_bytes())
                assert all(trace[k] == ref[k] for k in ("binary", "stage"))
            assert set(trace["tests"]) == {"torch.float16", "torch.bfloat16"}
            for trials in trace["tests"].values():
                assert [t["test"] for t in trials] == tests
                assert [t["flags"] for t in trials] == expected_flags
                assert all(t["elements"] == 8192 * 32 * 128 and 0 <= t["l2"] < .01 for t in trials)
                assert trials[0]["l2"] == trials[-1]["l2"] == 0
    if directory.name in ("b132","b142"):
        variant = 1184 if directory.name=="b132" else 1209
        for label, n in (("front",8), ("back",6)):
            cases=records[label]["tests"]
            assert records[label]["complete"] and len(cases)==4
            assert {(r["variant"],r["dtype"]) for r in cases} == {
                (v,dtype) for v in (1153,variant) for dtype in ("torch.float16","torch.bfloat16")}
            for r in cases:
                assert len(r["checks"])==n
                assert all(c["prior_elements_changed"]==0 for c in r["checks"])
        for label, v in (("stress",variant),("control",1153)):
            if label=="control" and variant==1209:
                continue
            assert records[label]["variant"]==v and len(records[label]["tests"])==2
            for trials in records[label]["tests"].values():
                assert len(trials)==13 and all(0<=t["l2"]<.01 for t in trials)
                assert max(t["flags"] for t in trials)==8192
    if directory.name=="b142":
        loops = [r["inner"] for r in records["linked"]["kernels"].values()]
        assert sum(int(x["histogram"].get("v_lshlrev_b64",0)==32) for x in loops)==6
        assert all(a["accuracy"]["1209"]["rescued_waves"]==0 for a in records["both"]["tests"])
        assert all(a["time"]["median_us"]["pv1209_full"]<a["time"]["median_us"]["pv1153_full"]
                   for a in records["both"]["tests"])
    if "alias" in records:
        case=records["alias"]
        proof=json.loads((directory.parent/m["notes"]["proofs"]/"both.json").read_bytes())
        assert case["binary"]==proof["binary"] and case["stage"]==proof["stage"]
        assert case["complete"] and set(case["trials"])=={"torch.float16","torch.bfloat16"}
        for trial in case["trials"].values():
            assert trial["metadata"]==dict(blocks=4096,maxima=256,equal=True)
            assert trial["prior_changed"]==0 and len(trial["cases"])==5
            assert all(r["unrelated_changes"]==0 and r["repaired"]==1 and 0<=r["max_abs"]<.01
                       for r in trial["cases"])
            x=next(r for r in trial["cases"] if r["case"]=="positive_alias")
            assert x["unbounded_error"]>1 and x["unbounded_flags"]==0
    if directory.name=="b132":
        full=records["real"]["tests"]
        assert len(full)==8 and all(t["layer"] in (0,1) for t in full)
        assert all(max(t["accuracy"]["1184"]["head_pv_l2"])<.01 for t in full)
    if "same_code_repeat" in records:
        from same_bytes import study
        assert m["notes"]["diagnostic"]
        study(records["both"],records["linked"],records["same_code_repeat"])
    if directory.name == "a206":
        from vector_pressure import study
        study(records["both"],records["linked"])
    if directory.name == "a194":
        from pressure_bound import study
        study(records["both"], records["linked"])
    if directory.name == "a130":
        from pressure_audit import analyze as perturbation
        check_pressure = perturbation(records["tail"], records["linked"])
        assert check_pressure["measured"]["combined"]["positive"] == 25
        assert check_pressure["measured"]["total_interaction"]["positive"] == 0
    if "equiv" in records:
        eq = records["equiv"]
        assert eq["complete"]
        for t in eq["tests"]:
            for x in t["results"].values():
                assert x["replays"] > 0 and not any(v for k, v in x.items() if k != "replays")
    if "moe" in records:
        moe = records["moe"]
        assert moe["complete"] and moe["correct"]["control"] and moe["source"]["graph_replays"] == 127
        assert [t["index"] for t in moe["tests"]] == [0, 60, 120, 191]
        for t in moe["tests"]:
            assert t["routes"] == 65536 and t["outputs"] == 8192 * 2048
            for boundary in ("through_down", "with_mix"):
                section = t[boundary]
                assert section["time"]["graph_replay_verified"]
                for label, accuracy in section["check"].items():
                    if not moe["correct"][label]:
                        continue
                    assert accuracy["codes_and_scales_exact"] and accuracy["down_exact"]
                    assert max(accuracy["down_l2"], accuracy["recovered_l2"]) < .01
                    if boundary == "with_mix":
                        assert accuracy["out_exact"] and accuracy["out_l2"] < .01
            if "parts" in t:
                cuts=t["parts"]
                assert cuts["exact"] and cuts["step"]=="per-route"
                assert set(cuts["binaries"])=={"0","4","16"} and cuts["bytes"]==65536*768*3
                for key in ("full","cuts"):
                    stats=cuts[key]
                    assert stats["graph_replay_verified"]
                    for label,timing in stats["samples_us"].items():
                        assert len(timing)==moe["args"]["rounds"] and min(timing)>0
                        assert statistics.median(timing)==stats["median_us"][label]
            if "hcu" in records:
                digests = {entry["sha256"] for entry in records["hcu"]}
                if t.get("mix256"):
                    assert t["mix256"]["sha256"] in digests
                for code in t.get("kernels", {}).values():
                    assert code["sha256"] in digests
    if "route" in records:
        t = records["route"]
        assert t["timing"]["graph_replay_verified"] and t["launches"] == 48
        made = t["checks"]["key"]
        assert made["native_id_rows"] == made["native_source_rows"] == made["stable_id_rows"] == 0
        assert 0 <= made["worst"] < .01
        assert made["binary"]["sha256"] in {x["sha256"] for x in records["hcu"]}
    if "delta" in records or "design" in records:
        test = records.get("delta", records.get("design"))
        assert test["complete"]
        src = json.loads((directory.parent / "span93" / "real.json").read_bytes())
        lookup = {(r["layer"], r["keys"]): r for r in src["tests"]}
        for t in test["tests"]:
            assert 0 <= t["active"] <= t["possible"]
            expected = lookup[t["layer"], t["keys"]]["accuracy"][str(t.get("variant",1153))]
            assert abs(t["l2"]["total"]-expected["pv_only_l2"]) < 1e-6
            assert all(abs(a-b) < 1e-6 for a,b in zip(
                t["relative"]["total"], expected["head_pv_l2"], strict=True))
    if "codec" in records:
        c=records["codec"]
        assert c["binary"]==json.loads((directory.parent/m["notes"]["proof"]/"both.json").read_bytes())["binary"]
        assert [r["case"] for r in c["tests"]]==["ties-even","both-sides","random"]
        for r in c["tests"]:
            assert r["count"]>0 and r["changed"][:3]==[0,0,0] and r["maximum"][:3]==[0,0,0]
    if "footprint" in records:
        t=records["footprint"]
        assert t["binary"]==json.loads((directory.parent/m["notes"]["library"]/"pages.json").read_bytes())["binary"]
        assert t["bus"]==bus and t["complete"] and t["diagnostic"] and t["mode"]==23 and t["merge"]==12
        assert t["physical"]["exact_partials"] and t["physical"]["exact_output"] and t["prepared_outside_graph"]
        for name in ("full","partial"):
            a=t["physical"][name]
            assert a["graph_replay_verified"] and set(a["samples_us"])==set(t["specs"])
            assert all(min(v)>0 and len(v)>=19 for v in a["samples_us"].values())
    if "traffic" in records or "order_study" in records:
        item=records.get("traffic",records.get("order_study"))
        assert item["bus"]==bus and item["complete"] and item["prepared_outside_graph"] and item["merge"]==12
        assert item["real_prefix"] and item["replayed_suffix"] and item["lengths"]==[32769,32831,32833,32895]
        if "traffic" in records:
            assert item["diagnostic"] and item["mode"]==23
            assert set(item["working_set"])=={"1","16","64","256"}
            groups=[item["placement"],*item["working_set"].values()]
        else:
            assert item["modes"] in (dict(plain=23,stride=38,quadratic=39,transpose=40),
                                     dict(plain=23,flip1=41,flip2=42,flip8=43,flip_xor=44),
                                     dict(plain=23,flip8=43,duplicate=45,duplicate_lead=46,lead1=47,lead2=48,lead8=49),
                                     dict(plain=23,flip8=43,duplicate=45,early_k=50,early_v=51,early_both=52,score_first=53))
            assert set(item["orders"])=={"random","sequential","wrapped"}
            groups=list(item["orders"].values())
            assert all(len(g["same_l2"])==4 and max(g["same_l2"])<.01 for g in groups)
        for g in groups:
            assert g["exact_partials"] and g["exact_output"]
            for phase in ("partial","full"):
                assert g[phase]["graph_replay_verified"]
                for key,val in g[phase]["samples_us"].items():
                    assert len(val)>=19 and min(val)>0
    if "prefill_quant" in records:
        for ph,rows in (("prefill",8192),("decode",1)):
            q=records[ph+"_quant"]
            assert q["complete"] and q["kind"]==ph and q["tests"]
            for t in [*q["tests"],q["stress"]]:
                for name in ("base","rcp","bits","bits2","bits8"):
                    assert t["verified"] and t["changes"][name]==0 and t["compiled"][name]["hash"]
            for t in q["tests"]:
                assert t["rows"]==rows and t["count"]>0 and t["timing"]["graph_replay_verified"]
    if "quotients" in records:
        a=records["quotients"]
        assert a["changed"]==a["pytorch_difference"]==0
        assert a["grid"]==[1,254] and a["widths"]==[4,32] and a["codes"]==1280
        assert a["elements"]==254*128*1280*2*2
    for block in ("down_cross", "mix_cross"):
        if block not in records:
            continue
        from down_study import validate as check_down
        item=records[block]
        assert ("mix_proof" in item) == (block == "mix_cross")
        assert item["expert"]["sha256"]==m["files"]["moe.json"] and item["board"]==bus
        assert item["summary"]==check_down(item,records["moe"],records["both"],records["joint"])
        assert item["decode_mv"]["library"]==records["mvproof"]["library"]
        assert item["decode_pages"]["library"]==records["pageproof"]["library"]
        from panel_contract import verify_rank
        verify_rank(item["decode_route"],item["decode_mv"],records["routing"]["binary"])
    if "qkv_cross" in records:
        from qkv_study import validate
        item = records["qkv_cross"]
        assert item["binary"]==records["both"]["binary"] and bus==item["board"]
        assert item["summary"]==validate(item,records["qkv_control"],records["joint"])
    if "qkv_unfinished" in records:
        from qkv_study import paired_records
        x=records["qkv_unfinished"]
        assert not x["complete"] and "summary" not in x and "qkv_cross" not in records
        assert x["binary"]==records["both"]["binary"] and x["board"]==bus
        assert paired_records(x,records["qkv_control"],records["joint"])==records["offline_pairs"]
    if "qkv_batch" in records:
        from qkv_traffic import review
        review(records["qkv_batch"])
    if "producer" in records:
        src = records["producer"]
        assert src["synthetic"] and src["complete"] and len(src["tests"]) == 4
        for t in src["tests"]:
            assert t["pages"] == 520 and t["times"]["graph_replay_verified"]
            for label in ("joint", "round"):
                q = t["check"][label]
                assert q["query_exact"] and q["all_page_bytes_exact"]
                assert all(0 <= x < .01 for x in q["implementation_l2"].values())
    if "joint" in records:
        q = records["joint"]
        if "prefill_layout" in q:
            from qkv_study import MODES
            assert q["prefill_layout"] in MODES and q["decode_layout"]=="round"
        assert q["query_exact"] and q["page_bytes_exact"] and q["calls"] == 192
        assert [v["index"] for v in q["records"]] == list(range(192))
        for r in q["records"]:
            assert r["rows"] == 8192
            for k in ("prefill", "row"):
                assert set(r[k]) == set("qkv") and all(0 <= n < .01 for n in r[k].values())
            if "1" in q["producer"]:
                assert r["row_binary"] == q["producer"]["1"]
    if "rank_gate" in records:
        q=records["rank_gate"]
        assert q["complete"] and q["library"]==records["isa"]["binary"] and q["board"]==bus
        assert len(q["layers"])==8 and len(set(q["layers"]))==8
        timing=q["timing"]
        assert timing["graph_replay_verified"] and timing["graph_batch"]>=5
        assert set(q["tests"])==set(timing["samples_us"])==set(timing["median_us"])
        assert "0" in q["tests"] and isinstance(q["actual_logits"],bool)
        for mode,t in q["tests"].items():
            assert t["ids_equal"] and t["changed"]==0 and 0<=t["worst_weight"]<1.e-5
            values=timing["samples_us"][mode]
            assert min(values)>0 and len(values)>=31 and statistics.median(values)==timing["median_us"][mode]
        assert sum("rank_wave_mv" in name for name in records["isa"]["kernels"])==len(q["tests"])-1
    if "mv" in records:
        q = records["mv"]
        assert q["complete"] and q["library"] == records["isa"]["binary"] and q["bus"] == bus
        assert set(q["tests"]) == {"gate", "qkv", "o", "o_full"}
        layers = q["source"]["layers"]
        assert len(set(layers)) == 8 and len(q["source"]["items"]) == 24
        assert q["source"]["counts"] == dict.fromkeys(("gate", "o", "qkv", "raw"), 48)
        if "rounding" in q:
            assert q["rounding"]["changed"] == 0 and q["rounding"]["terms"] == 78_315_520
        assert any("v_dot4_i32_i8" in x["inner"]["histogram"] for x in records["isa"]["kernels"].values())
        for trial in q["tests"].values():
            stats = trial["timing"]
            assert stats["graph_replay_verified"] and stats["graph_batch"] > 0
            assert set(trial["check"]) == set(stats["median_us"]) == set(stats["samples_us"])
            for name, same in trial["check"].items():
                assert same["changed"] == [0]*len(layers) and same["l2"] == [0.]*len(layers)
                samples = stats["samples_us"][name]
                assert len(samples) >= 15 and min(samples)>0 and statistics.median(samples) == stats["median_us"][name]
    if "mvproof" in records:
        q = records["mvproof"]
        design = json.loads((directory.parent / m["notes"]["mv"] / "mv.json").read_bytes())
        checked = directory.parent / m["notes"]["attention"]
        assert q["verified"] and q["shadow"] and q["replays"] == 127 and q["steps"] == 6096
        assert bus == q["bus"] == design["bus"] and q["library"] == design["library"]
        assert q["route"] == json.loads((checked/"routing.json").read_bytes())["binary"]
        assert q["attention"] == json.loads((checked/"both.json").read_bytes())["binary"]
        assert q["modes"].keys() == q["tests"].keys() == q["captured"].keys()
        from panel_contract import RANK_MODES
        mode=q["modes"].get("gate")
        if mode in RANK_MODES:
            r=q["ranking"]
            assert r["binary"]==dict(sha256=q["library"],mode=mode,symbol="rank_wave_mv")
            assert r["mode"]==mode and r["steps"]==6096 and r["verified"]
            assert r["expert_mismatch"]==0 and 0<=r["max_l2"]<1e-5
            assert design["rank"]["actual_logits"]
            a=design["rank"]["modes"][str(mode)]
            assert a["experts_exact"] and 0<=a["worst_l2"]<1e-5
        for tag, result in q["tests"].items():
            op = design["tests"]["o_full" if tag=="o" else tag]
            assert str(q["modes"][tag]) in op["check"] and q["captured"][tag] == 48
            assert result["elements"] == {"o":2048,"gate":8*1536}[tag] * q["steps"]
            assert result["changed"] == result["bad_rows"] == 0
            assert result["max_l2"] == result["l2"] == 0.
    if "design" in records and "protection" in records["design"]:
        q = records["design"]
        assert q["complete"] and q["diagnostic"] and q["protection"] == "fixed to 1153"
        shapes = {(l,n) for l in (0,1,12,24,36,45,47) for n in (8192,16384,24576,32768)}
        for trial in q["tests"]:
            shapes.remove((trial["layer"],trial["keys"]))
            assert trial["variant"] == 1153
            for key in ("total", "if_v_exact", *trial["fit"]):
                v = trial["relative"][key]
                assert len(v)==32 and min(v)>=0 and max(v)<10 and 0<=trial["l2"][key]<1
        assert not shapes
    if "natural" in m["notes"] and "joint" in records:
        natural = directory.parent / m["notes"]["natural"]
        cfg = json.loads((natural/(m["notes"]["label"]+".json")).read_bytes())["config"]
        assert cfg["producer_sha"] == m["files"]["joint.json"]
        if "out_rows" in records["joint"] or "out_rows" in cfg["producer"]:
            from o_contract import validate as validate_rows
            validate_rows(records["joint"]["out_rows"],records["mvproof"]["out_rows"],cfg["producer"]["out_rows"])
        assert cfg["variant"] in records["both"]["args"]["variants"]
        assert cfg["bus"]==bus and cfg["binary"]==binary and cfg["stage"]==stage
        assert cfg["producer"]["binary"] == records["joint"]["producer"]
        from panel_contract import verify_rank
        verify_rank(cfg["decode_route"],cfg.get("decode_mv",{}),records["routing"]["binary"])
        from system_study import parse
        from panel_contract import validate as layout, verify_live
        pv,cols,names=parse(cfg["dataflow"])
        from system_study import mix_stamp
        mix_stamp(cfg,cfg)
        assert pv==cfg["variant"] and cols==256 and names
        assert cfg["expert_next"]["calls"]==dict.fromkeys(names,192)
        mv=cfg.get("decode_mv",{})
        gate=layout(mv.get("modes",{}).get("gate"),cfg["dataflow"])
        if gate:
            verify_live(mv["storage"],cfg["expert_next"]["calls"],gate,names=names)
            assert records["mvproof"]["dataflow"]==cfg["dataflow"]==records["pageproof"]["dataflow"]
        for t in records["moe"]["tests"]:
            assert cfg["expert_next"]["code"] == {n:t["kernels"][n] for n in names}
            assert cfg["mixer"]["code"] == t["mix256"]
        if "decode_pages" in cfg:
            fast = cfg["decode_pages"]
            assert not fast["shadow"]
            assert all(fast[k]==records["pageproof"][k] for k in
                       ("choice","library","geometry","merge","captured"))
        if "decode_mv" in cfg:
            mv = cfg["decode_mv"]
            assert not mv["shadow"] and mv["library"] == records["mvproof"]["library"]
            for name,mode in mv["modes"].items():
                assert mode == records["mvproof"]["modes"][name] and mv["captured"][name] == 48
        from bridge_check import bound,tail_checked
        bound(cfg,records.get("mvproof",{}),bus=bus,binary=binary,plan=cfg.get("refinement"))
        if "wave_tail" in cfg:
            tail_checked(records["wave_tail"],records["tail_isa"],records["mvproof"])
        if cfg.get("refinement",{}).get("format") == 2:
            from prefill_rules import validated
            validated(cfg["refinement"], records["both"])
    if "live" in records:
        snap, ref = records["live"], records["checked"]
        assert snap["diagnostic"] and ref["verified"] and ref["complete"]
        assert ref["snapshot"] == m["files"]["live.json"]
        assert ref["case"] == snap["case"] and ref["prompt_digest"] == snap["prompt_digest"]
        assert snap["producer"] == m["files"]["joint.json"] and snap["board"] == bus == ref["board"]
        src = directory.parent / m["notes"]["proofs"]
        proof = json.loads((src/"both.json").read_bytes())
        assert proof["binary"] == binary and proof["stage"] == stage and proof["verified"]
        assert snap["keys"] == [8192,16384,24576,32768] and snap["layers"]==ref["layers"]
        audit = snap["audit"]
        fused=any(k in audit for k in ("norm_router","hidden_qkv","wave_tail"))
        assert ("fused_reference" in m["notes"])==fused
        if fused:
            origin=directory.parent/m["notes"]["fused_reference"]
            assert json.loads((origin/"manifest.json").read_bytes())["source"]==m["source"]
            same_graph_capture(snap,json.loads((origin/"solo.json").read_bytes()))
        assert audit["graph_replays"]==127 and audit["frozen_output_steps"]==128
        assert [n for n in audit["scheduled_items"] if n]==[8192]*4+[1]*127
        assert audit["pv"]["calls"]==192 and audit["producer"]["calls"]==192
        plan={(l,n) for l in ref["layers"] for n in snap["keys"]}
        ids={(x["layer"],x["keys"]):x for x in snap["records"]}
        assert set(ids)==plan and len(plan)==len(snap["records"])==len(ref["tests"])
        for row in ref["tests"]:
            key=row["layer"],row["keys"]
            plan.remove(key)
            assert all(row[k]==v for k,v in ids[key].items())
            assert row["variant"] in proof["args"]["variants"] and row["elements"]==8192*32*128
            assert 0<=row["same_l2"]<.01
            for k in ("head_same_l2","head_pv_l2","head_actual_l2"):
                assert len(row[k])==32 and all(math.isfinite(a) and a>=0 for a in row[k])
        from head_report import describe
        tails=describe(ref)
        policy=audit["pv"].get("refinement")
        if policy and policy.get("format")==2:
            from prefill_rules import validated
            actual=validated(policy,proof)
            assert all(t["variant"]==actual[t["keys"],t["layer"]] for t in ref["tests"])
        if len(ref["layers"])==48:
            assert tails["rescues"]==audit["pv"]["rescue_waves"]
            if policy:
                assert tails["variant_histogram"]==audit["pv"]["effective"]
    if "snapshot" in m["notes"] and ("bounds" in records or "replay" in records):
        source = directory.parent / m["notes"]["snapshot"] / "live.json"
        obs = records.get("bounds",records.get("replay"))
        assert obs["complete"] and obs["snapshot"]==sha(source)
        if "bounds" in records:
            assert obs["tokens"]==len(obs["rows"])*8192*4
            for r in obs["rows"]:
                cap=max(q*k for q,k in zip(r["per_head_q"],r["per_head_k"]))
                assert math.isclose(cap*math.log2(math.e)/math.sqrt(128),r["bound"],rel_tol=1e-5)
        else:
            assert obs["numerical_only"]
            for trial in obs["tests"]:
                assert len(trial["head_pv_l2"])==32
                assert all(math.isfinite(a) and a>=0 for a in trial["head_pv_l2"])
                if obs["query_set"].get("direction"):
                    v=trial["direction"]
                    assert all(len(v[k])==32 for k in ("score","pv","cross","total"))
                    for a,b,c,t in zip(v["score"],v["pv"],v["cross"],v["total"],strict=True):
                        assert min(a,b,t)>=0 and abs(c)<=2*a*b+1.e-8
                        assert math.isclose(a*a+b*b+c,t*t,abs_tol=2.e-10,rel_tol=2.e-4)
    if "activity" in records:
        from activity_report import verify, expected_launches
        activity=records["activity"]
        assert activity["expected"]==expected_launches(records["solo"])
        for step in activity["chunks"]:
            assert step["calls"].get("cross_norm",0)==(47 if "mix_reference" in records["solo"] else 0)
        verify(activity)
        assert activity["graph"]==records["spans"]["summary"]
        assert activity["nodes"]==records["spans"]["nodes"]
        assert activity["layout"]==records["spans"]["layout"]
    if "spans" in records:
        z = records["spans"]
        run = records["solo"]
        assert len(z["per_graph"]) == 127 and len(z["layout"]) == 64
        assert z["nodes"] == sum(t["count"] for t in z["kernels"])
        assert all(t["inside_us"] > t["empty_inside_us"] >= 0 for t in z["per_graph"])
        assert z["summary"]["all_spans_ms"] <= z["summary"]["annotated_phase_ms"] + 1.
        assert abs(z["summary"]["inside_ms"] - z["summary"]["device_union_ms"]
                   - z["summary"]["empty_inside_ms"]) < .001
        assert abs(sum(x["ms"] for x in z["kernels"])-z["summary"]["device_union_ms"])<1.
        def nodes(label):
            return sum(t["count"] for t in z["kernels"] if label in t["symbol"])
        audit = run["samples"][0]["audit"]
        from system_study import mix_stamp
        for row in run["warmup"]+run["samples"]:
            mix_stamp(run,row["audit"])
        direct=False
        if "producer" in audit:
            assert nodes("_produce") == audit["producer"]["captured"]
            if "out_rows" in audit["producer"]:
                from o_contract import validate as validate_rows
                shadow=records["mvproof"]["out_rows"]
                direct="direct_mode" in shadow
                assert nodes("_o_rows")==48*(not direct) and nodes("_encode_o_projection")==0
                assert nodes("_o_direct")==48*direct
                for row in run["samples"]+run["warmup"]:
                    validate_rows(records["joint"]["out_rows"],shadow,row["audit"]["producer"]["out_rows"])
        choices=set(m["notes"].get("epilogues",[]))
        if choices:
            assert choices<={"router","hidden","tail"}
            for step,name in (("router","norm_router"),("hidden","hidden_qkv"),("tail","wave_tail")):
                assert (step in choices)==(name in audit)==(name in records["mvproof"])
            peer=directory.parent/m["notes"]["baseline"]
            stamp=json.loads((peer/"manifest.json").read_bytes())
            assert stamp["source"]==m["source"] and stamp["board"]==m["board"]
            ref=json.loads((peer/"solo.json").read_bytes())
            assert all(ref[k]==run[k] for k in ("binary","dataflow","refinement","stage"))
            assert json.loads((peer/"spans.json").read_bytes())["nodes"]==z["nodes"]+48*len(choices)-int("hidden" in choices)+48*direct
            assert nodes("_decode_gemv")==96-47*("hidden" in choices)-48*direct
            assert nodes("_rmsnorm")==97-48*("router" in choices)-47*("hidden" in choices)
            from bridge_check import bound,tail_checked
            for sample in run["samples"]+run["warmup"]:
                bound(sample["audit"],records["mvproof"],bus=bus,binary=binary,plan=run["refinement"],expected=choices)
            if "tail" in choices:
                tail_checked(records["wave_tail"],records["tail_isa"],records["mvproof"])
                assert nodes("tail_wave_mv<")==48
                assert nodes("_decode_down_and_combine")==nodes("_swiglu_int8")==0
            else:
                assert nodes("_decode_down_and_combine")==nodes("_swiglu_int8")==48
        if "router" in choices:
            saved=records["mvproof"]["norm_router"]
            assert saved["rows"]==6096 and saved["layers"]==list(range(48)) and saved["checked"]
            assert saved["rank_order"]==saved["membership"]==saved["selected_logit_changes"]==saved["weight_changes"]==0
            assert saved["changed_outputs"]==[0]*4 and 0<=saved["max_row_l2"]<.01
            assert saved["sites"]==run["refinement"] and saved["attention"]==run["binary"] and saved["bus"]==bus
            assert nodes("_route_norm")==48
            for sample in run["samples"]+run["warmup"]:
                r=sample["audit"]["norm_router"]
                assert not r["shadow"] and r["layers"]==saved["layers"] and r["binary"]==saved["binary"]
        if "hidden_qkv" in audit or "hidden_qkv" in records.get("mvproof",{}):
            saved=records["mvproof"]["hidden_qkv"]
            assert saved["shadow"] and saved["verified"] and saved["rows"]==47*127
            assert saved["changes"]==[0]*6 and saved["different_rows"]==0
            assert saved["different_by_layer"]==[0]*47 and saved["layers"]==list(range(1,48))
            assert saved["mode"]==[16,True,256] and re.fullmatch("[0-9a-f]{64}",saved["compiled"]["hash"])
            for sample in run["samples"]+run["warmup"]:
                live=sample["audit"]["hidden_qkv"]
                assert not live["shadow"] and all(live[k]==saved[k] for k in ("compiled","mode","layers"))
            assert nodes("_hidden_linear")==47 and nodes("_rmsnorm")==50-48*("router" in choices) and nodes("_decode_gemv")==49-48*direct
            peer=directory.parent/m["notes"]["baseline"]
            stamp=json.loads((peer/"manifest.json").read_bytes())
            assert stamp["source"]==m["source"] and stamp["board"]==m["board"]
            ref=json.loads((peer/"solo.json").read_bytes())
            assert all(ref[k]==run[k] for k in ("binary","dataflow","refinement","stage"))
            assert choices or json.loads((peer/"spans.json").read_bytes())["nodes"]==z["nodes"]+47
        if "decode_route" in audit:
            integrated=audit["decode_route"]["mode"]=="panel-rank"
            assert nodes("_rank8") == (0 if integrated else audit["decode_route"]["captured"])
            assert nodes("rank_wave_mv<")== (48 if integrated else 0)
        if "decode_mv" in audit:
            mv = audit["decode_mv"]
            # Both rank_wave_mv and tail_wave_mv include the string "wave_mv".
            # Only rank and the regular GEMVs are counted by decode_mv.modes.
            assert nodes("tail_wave_mv<") == 48 * ("tail" in choices)
            assert nodes("wave_mv<") - nodes("tail_wave_mv<") == 48*len(mv["modes"]) and not mv["shadow"]
            from panel_contract import validate, LAYOUTS
            mode=mv["modes"].get("gate")
            panel=validate(mode,run["dataflow"])
            if panel and mode in (81,85,86,87):
                assert not nodes("panel_wave_mv<") and nodes("rank_wave_mv<")==48
                width={81:2,85:2,86:4,87:8}[mode]
                packed="false" if mode==81 else "true"
                assert nodes(f"rank_wave_mv<64, false, {packed}, {width}>")==48
            elif panel:
                n,k=LAYOUTS[panel]
                width=1 << ((mode-40)//10)
                symbol=f"panel_wave_mv<{n}, {k}, {width}>"
                assert nodes(symbol)==nodes("panel_wave_mv<")==mv["captured"]["gate"]==48
                assert not nodes("wave_mv<1536, 2048,")
            else:
                assert not nodes("panel_wave_mv<")
                assert nodes("wave_mv<1536, 2048,") == mv["captured"].get("gate",0)
            assert nodes("wave_mv<2048, 4096,") == mv["captured"].get("o",0)
        if "decode_pages" in audit:
            assert nodes("page_pair") == audit["decode_pages"]["captured"]
            if audit["decode_pages"]["choice"]=="flip8":
                assert nodes("page_pair_serial<43>")==48
                parity=records["pageproof"]["decode_prefix"]
                assert parity["layers"]==48 and parity["per_layer"]==512 and parity["replay"]==127
                assert all(128<=low<=high<=256 for low,high in parity["dominant_first_parity"].values())
            assert not nodes("decode_page_wave")
    if "pages" in records:
        z = records["pages"]
        assert z["bus"]==bus and z["complete"] and z["real_prefix"] and z["replayed_suffix"]
        assert z["lengths"] == [32769,32831,32833,32895] and z["layers"] == [0,1,23,47]
        for tag, obj in z["tests"].items():
            assert len(obj["same_l2"])==4
            assert all(0<=u<.01 for u in obj["same_l2"])
            if obj["mode"] in (31,32,33,34,35,36,37):
                assert obj["diagnostic"] and obj["radix"]=={31:1,32:254,33:128,34:254,35:256,36:256,37:256}[obj["mode"]]
                assert len(obj["head_l2"])==4 and all(len(row)==32 for row in obj["head_l2"])
                assert all(math.isfinite(u) and u>=0 for row in obj["head_l2"] for u in row)
                assert len(obj["change_l2"])==4 and all(math.isfinite(u) and u>=0 for u in obj["change_l2"])
            else:
                assert all(0<=u<.01 for u in obj["change_l2"])
            assert z["full"]["median_us"][tag] > 0
        for cut in ("partial","merge","full"):
            assert z[cut]["graph_replay_verified"]
        for symbol, info in records["isa"]["kernels"].items():
            assert info["wavefront_size"] == 64
            pages_per_wave = 2 if "page_pair_serial" in symbol else 1
            digits=bool(re.search(r"page_pair_serialILi3[1-7]EE",symbol))
            assert info["wave_mmac"]["v_mmac_i32_16x16x32_i8"] == (32 if digits else 16) * pages_per_wave
            assert info["wave_mmac"]["v_mmac_f32_16x16x16_f16"] == (0 if digits else 32) * pages_per_wave
            if pages_per_wave == 2:
                assert not info["inner"]["barriers"] and info["group_segment_fixed_size"] == 0
    if "routing" in records:
        q = records["routing"]
        assert q["verified"] and q["rows"] == 48 * 127 and q["bus"] == bus
        assert q["attention"] == records["both"]["binary"] and q["same_binary"]
        assert q["native_id_mismatch"] == q["stable_id_mismatch"] == q["source_mismatch"] == 0
        assert q["replays"] == 127 and q["calls"] == 48 and 0 <= q["worst_native_l2"] < .01
    if "anchor" in records:
        # The frozen 1119 worker has none of the new producer or expert hooks.
        # Require the same binary and commit as each fixed-trajectory candidate.
        from schedule_audit import TRAJECTORY, TIMES
        base=records["anchor"]
        assert base["complete"] and not base["natural"] and base["variant"]==1119
        assert base["dispatch"]["pci_bus_id"]==bus and base["graph_mode"]=="FULL_DECODE_ONLY"
        assert (base["input_tokens"],base["output_tokens"],base["chunk"])==(32768,128,8192)
        assert base["capture"]["packed_k_decode"]==48 and len(base["samples"])>=16
        opt=base["options"]
        assert not opt["enable_prefix_caching"] and not opt["enforce_eager"]
        assert opt["tensor_parallel_size"]==opt["max_num_seqs"]==1 and opt["max_num_batched_tokens"]==8192
        assert not set(base).intersection(("dataflow","expert_proof","producer_check","mv_proof"))
        assert base["median"]=={k:statistics.median(t[k] for t in base["samples"]) for k in TIMES}
        assert m["notes"]["against"]
        for other in m["notes"]["against"]:
            peer=directory.parent/other
            info=json.loads((peer/"manifest.json").read_bytes())
            assert info["source"]==m["source"] and info["board"]==m["board"]
            assert info["files"]["solo.json"]==sha(peer/"solo.json")
            test=json.loads((peer/"solo.json").read_bytes())
            assert base["binary"]==test["binary"] and base["stage"]==test["stage"]
            assert len(base["samples"])==len(test["samples"])
            op=json.loads((peer/"both.json").read_bytes())
            assert op["verified"] and 1119 in op["args"]["variants"] and op["binary"]==base["binary"]
        for r in base["warmup"]+base["samples"]:
            a=r["audit"]
            assert r["output_token_sha256"]==TRAJECTORY and a["frozen_output_steps"]==128
            assert a["graph_replays"]==127 and [n for n in a["scheduled_items"] if n]==[8192]*4+[1]*127
            assert a["pv"]["by_keys"]==dict.fromkeys(("8192","16384","24576","32768"),48)
            assert a["pv"]["variant"]==1119 and a["pv"]["calls"]==192
            assert not set(a).intersection(("expert_next","decode_route","decode_mv","decode_pages","producer"))
    if "solo" in records:
        from system_study import hit_proof
        from schedule_audit import TRAJECTORY, TIMES
        run = records["solo"]
        assert run["complete"] and not run["natural"] and run["graph_mode"] == "FULL_DECODE_ONLY"
        assert run["dispatch"]["pci_bus_id"] == bus and run["capture"]["packed_k_decode"] == 48
        opt = run["options"]
        assert not opt["enable_prefix_caching"] and not opt["enforce_eager"]
        assert opt["tensor_parallel_size"] == opt["max_num_seqs"] == 1
        assert opt["max_num_batched_tokens"] == run["chunk"] == 8192
        assert run["input_tokens"] == 32768 and run["output_tokens"] == 128
        assert run["variant"] in records["both"]["args"]["variants"]
        assert run["median"] == {k: statistics.median(t[k] for t in run["samples"]) for k in TIMES}
        trace = directory.parent / m["notes"]["expert"] / "moe.json"
        assert sha(trace) == run["expert_proof"]["sha256"]
        for r in run["warmup"] + run["samples"]:
            a = r["audit"]
            assert r["output_token_sha256"] == TRAJECTORY and a["frozen_output_steps"] == 128
            assert a["graph_replays"] == 127 and [n for n in a["scheduled_items"] if n] == [8192]*4 + [1]*127
            assert a["pv"]["by_keys"] == dict.fromkeys(("8192","16384","24576","32768"),48)
            assert a["pv"]["variant"] == run["variant"] and a["pv"]["calls"] == 192
            hit_proof(a, run["dataflow"], run["expert_proof"])
            if "producer_check" in run:
                check = run["producer_check"]
                assert check["sha256"] == m["files"]["joint.json"]
                item = a["producer"]
                assert item["binary"] == records["joint"]["producer"] and not item["checked"]
                assert item["method"] == records["joint"].get("prefill_layout","round")
                assert item["captured"] == (0 if item["setting"] == "prefill" else 48)
                assert item["calls"] == (0 if item["setting"] == "decode" else 192)
            if "route" in run:
                from panel_contract import verify_rank
                verify_rank(a["decode_route"],a.get("decode_mv",{}),records["routing"]["binary"])
            if "mv_proof" in run:
                evidence = run["mv_proof"]
                proj = a["decode_mv"]
                assert proj == run["capture"]["projection_capture"] and not proj["shadow"]
                assert evidence["verified"] and evidence["steps"] == 6096 and evidence["replays"] == 127
                assert proj["modes"].items() <= evidence["modes"].items()
                assert proj["library"] == evidence["library"]
                assert all(proj["captured"][k] == 48 and evidence["tests"][k]["changed"] == 0
                           for k in proj["modes"])
    if "pageproof" in records:
        q=records["pageproof"]
        page=json.loads((directory.parent/m["notes"]["pages"]/"pages.json").read_bytes())
        assert q["verified"] and q["lengths_ok"] and q["lengths"] == [32769,32895]
        assert q["rows"] == q["exact_rows"] + q["mismatch_rows"] == 6096
        assert q["mismatch_elements"] >= q["mismatch_rows"] >= 0
        if "premerge_changed" in q:
            assert q["premerge_changed"] == dict.fromkeys(("numerator","maximum","mass","prior_merge"),0)
        assert 0 <= q["l2"] <= q["worst_l2"] < .01
        assert len(q["max_layer_l2"]) == 48 and max(q["max_layer_l2"]) == q["worst_l2"]
        assert q["shadow"] and q["replays"]==127 and q["captured"]==48
        if "mvproof" in records and records["mvproof"]["modes"].get("gate",0)>=40:
            assert q["dataflow"]==records["mvproof"]["dataflow"]
            if "solo" in records:
                assert run["dataflow"]==q["dataflow"]
        assert q["bus"] == bus == page["bus"] and q["library"] == page["binary"]
        assert q["merge"] == page["tests"][q["choice"]]["merge_code"]
        assert q["attention"] == records["both"]["binary"] and q["route"]==records["routing"]["binary"]
        if "solo" in records:
            for r in run["warmup"]+run["samples"]:
                fast=r["audit"]["decode_pages"]
                assert all(fast[k]==q[k] for k in ("choice","library","geometry","merge","captured"))
                assert not fast["shadow"] and run["capture"]["matrix_mode5"]==0
    if "summary" in records and "order" in m["notes"]:
        from next_stage import comparison
        expected=records["summary"]
        assert expected["draws"]==20000
        arms={k:records[k] for k in m["notes"]["order"]}
        assert all(v["config"]["bus"]==bus for v in arms.values())
        if m["notes"].get("o_pair"):
            from o_pair import verify
            verify(arms)
        observed=comparison(arms,expected["draws"])
        def same(x,y):
            if isinstance(x,dict):
                return x.keys()==y.keys() and all(same(x[k],y[k]) for k in x)
            if isinstance(x,list):
                return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
            if isinstance(x,float):
                return math.isclose(x,y,rel_tol=2.e-11,abs_tol=2.e-9)
            return x==y
        assert same(expected,observed), directory
    if "panel_cross" in records:
        from panel_study import analyze as panel_cross
        x=records["panel_cross"]
        assert x["board"]==bus and x["route"]==records["routing"]["binary"]
        for key,f in (("producer","joint"),("mv","mvproof"),("pages","pageproof"),("proof","both")):
            assert x[key]==m["files"][f+".json"]
        assert x["projection"]==records["joint"]["producer"]
        assert x["expert"]["sha256"]==m["files"]["moe.json"]
        assert x["decode_mv"]["library"]==records["mvproof"]["library"]
        assert x["decode_pages"]["library"]==records["pageproof"]["library"]
        assert x["summary"]==panel_cross(x,records["both"],records["moe"])
    if "sites" in records:
        import site_study
        info=records["sites"]
        assert site_study.analyze(info,records["both"])==info["summary"]
        assert info["board"]==bus and info["route"]==records["routing"]["binary"]
        assert info["producer"]==m["files"]["joint.json"]
    if "system" in records:
        from system_study import analyze as crossover
        run = records["system"]
        assert run["board"] == bus and run["proof"] == m["files"]["both.json"]
        assert crossover(run) == run["summary"]
        assert {int(s.split("/")[0]) for s in run["arms"]} <= set(records["both"]["args"]["variants"])
        if run["moe"]:
            method = m["notes"]["expert"]
            trace = directory.parent / method / "moe.json"
            assert sha(trace) == run["moe"]["sha256"]
            for row in json.loads(trace.read_bytes())["tests"]:
                assert row["mix256"] == run["moe"]["mix256"]
                assert all(row["kernels"][k] == v for k, v in run["moe"].get("kernels", {}).items())
    if "switch" in records:
        run = records["switch"]
        op = records["both"]
        assert bus == run["board"]
        assert m["files"]["both.json"] == run["proof"]
        assert set(run["ids"]) <= set(op["args"]["variants"])
        assert set(op["args"]["keys"]) == {8192, 16384, 24576, 32768}
        assert set(op["args"]["dtypes"]) == {"fp16", "bf16"}
        assert analyze(run) == run["summary"]
    if "recheck" in records:
        r = records["recheck"]
        assert r["graph"] == "FULL_DECODE_ONLY" and r["replays"] == 127
        assert list(r["hits"].values()) == [48] * 4 and r["variant"] == 1119
        assert r["source"] == m["source"] and records["fixed"]["device"] == bus
        assert records["receipt"]["proof"]["sha256"] == m["files"]["both.json"]
        prof = records["profile"]
        assert prof["same_layout_replays"] == prof["graph_count"] == 127
    print(directory.name, m["source"][:12], len(records), "records")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    base = Path(__file__).with_name("next_evidence")
    assert (base / "r0").is_dir()
    for x in sorted(base.iterdir()):
        if x.is_dir():
            check(x)
