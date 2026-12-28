"""Check public short-prefix evidence without private checkpoints or a device."""
from pathlib import Path
import argparse
import json
import math
from statistics import median
from score_lengths import compare
from length_driver import CONTEXTS,STEM,METRICS
from prefix_logits import compare as verify_logits
from score_panel import calculate as calculate_qa
from decode_screen import summary as decode_screen

EVIDENCE=Path(__file__).resolve().parents[1]/"evidence"
SHORT={"8192":48,"16384":48}
LONG={"24576":96,"32768":96}


def read(name):
    return json.loads((EVIDENCE/(name+".json")).read_bytes())


def samples(d,center="ms"):
    for series in d.values():
        a=series["samples_ms"]
        assert len(a) in (9,11)
        assert all(math.isfinite(t) and t>0 for t in a)
        assert median(a)==series[center]


def op_timing(x):
    for k,v in x["ms"].items():
        assert len(x["samples"][k])==9
        assert median(x["samples"][k])==v>0
        assert math.isclose(x["relative"][k],v/x["ms"]["custom"])
    if "host" in x:
        op_timing(x["host"])


def check_boundary(run,ref,require_logits=True):
    orig=ref["formal"]
    f=run["formal"]
    assert run["board"]==f["board"]==orig["board"]
    assert run["binary"]==f["k640"]==orig["k640"]
    assert f["n"]==9 and f["audited_rows"]==18
    assert f["mode"]==orig["mode"]=="FULL_DECODE_ONLY"
    assert f["direct_per_request"]==f["early_per_request"]==SHORT
    assert f["launches_per_request"]==LONG and f["internal_route"]=="candidate"
    assert f["request"]==orig["request"]
    assert len(f["sampler_sha"])==64 and f["sampler_sha"]==read("prefix_xpipep7")["sample"]
    assert f["early_sha"]==read("prefix_placement")["binary"]
    if require_logits:
        assert len(orig["layout_proof"]["stock"])==4
        assert orig["layout_proof"]["stock"]==f["layout_proof"]["stock"]
    assert len(f["seconds"])==9
    for i,k in enumerate(METRICS):
        assert math.isclose(f["medians"][k],median(x[i] for x in f["seconds"]))
    assert set(run["tail"])=={"144","191"}
    for b in run["tail"].values():
        assert b["verified_full_writes"] and b["independently_checked_guard"]
        assert b["pytorch"]["checked_values"]==33554432
        assert 0<=b["pytorch"]["l2"]<.01
    for tag,contexts in [("four-0",CONTEXTS),("tail-47",(32768,))]:
        v=run[tag]
        assert v["short_sha"]==f["early_sha"]
        assert v["history"]=={str(n):f["k640"] for n in contexts if n>16384}
        assert set(v["by_context"])==set(map(str,contexts))
        op_timing(v["aggregate"])
        for n in contexts:
            x=v["by_context"][str(n)]
            op_timing(x)
            ref=x["pytorch"]
            assert ref["checked_values"]==33554432 and 0<=ref["l2"]<.01


def check_probes(ref):
    base=ref["formal"]
    x,y,t,g=[read(f"prefix_{k}") for k in ("xcostd","xflowp7","xpipep7","placement")]
    assert x["board"]==y["board"]==t["board"]==g["board"]==base["board"]
    assert x["binary"]==base["early_sha"]
    for ctx in SHORT:
        p=x["report"][ctx]
        assert p["exact"]
        for m in ("times","pipeline","lanes"):
            samples(p[m])
        for plan in y["blocks"][ctx]["states"].values():
            assert set(plan["deltas"])=={"aug","dummy","upper"}
            assert not any(plan["deltas"].values())
        samples(y["blocks"][ctx]["timing"])
        q=t["blocks"][ctx]
        assert q["exact"] and q["repairs"]==0
        assert q["calibration_calls"]["direct"]>0 and not q["calibration_calls"]["base"]
        samples(q["timing"])
        v=g["blocks"][ctx]
        assert len(v)==12 and not any(any(row["diffs"].values()) for row in v.values())
        samples(v,"median_ms")
    for model in read("prefix_profile").values():
        for k,s in model["ms"].items():
            assert s["n"]==(1 if k=="P" else 127)
            assert math.isclose(sum(s["events"].values()),s["covered"])
            assert s["uncovered"]>=0 and math.isclose(s["covered"]+s["uncovered"],s["wall"])


def optional(name):
    return (EVIDENCE/(name+".json")).is_file()


def check_tags(note,board):
    """Digest the exact expected FP16 values, including inactive output sentinels."""
    import struct
    from hashlib import sha256
    assert note["board"]==board and note["done"]
    assert note["shape"]==[260,32,128] and note["unit"]==160000 and note["repeats"]==5
    assert set(note["rows"])=={"full","prefix","mid","scattered","alternating","empty"}
    for mask,row in note["rows"].items():
        enabled=set(row["active"])
        assert all(0<=j<65 for j in enabled) and len(enabled)==len(row["active"])
        if mask=="scattered":
            assert len(enabled)==17
        else:
            assert enabled==set(dict(full=range(65),prefix=range(17),mid=range(32,65),
                                     alternating=range(0,65,2),empty=[])[mask])
        target=sha256()
        for idx in range(1040):
            target.update(struct.pack("<e",(idx+1)/128 if idx//16 in enabled else -1)*1024)
        expected={f"{k}_{stride}_{s}" for k in ("loop","static") for stride in (1,69) for s in (1,2)}
        if mask=="full":
            expected|={"stock","plain_1_2","plain_69_2"}
        assert set(row["trials"])==expected
        for name,trials in row["trials"].items():
            assert len(trials)==note["repeats"]
            for item in trials:
                assert item["bad"]==item["untouched"]+item["other_tag"]+item["other_value"]
                assert item["bad"]<=len(enabled)*16384
                assert item["extra"]<=(65-len(enabled))*16384
                assert len(item["first"])==min(4,item["rectangles"])
                assert (item["bad"]+item["extra"]==0)==(target.hexdigest()==item["digest"])
                if name=="stock" or name.startswith("plain_") or name.endswith("_1"):
                    assert item["digest"]==target.hexdigest(),(mask,name)


def check_trace(path,control,ctx):
    data=read(path)
    for name,row in data.items():
        f=control[name]
        assert row["ctx"]==ctx and row["board"]==f["board"]
        for k in ("short","k640","decode_native_counts","live_decode"):
            assert row.get(k)==f.get(k)
        for stage,x in row["ms"].items():
            assert x["n"]==(ctx//8192 if stage=="P" else 127)
            assert math.isclose(sum(x["events"].values()),x["covered"]) and x["uncovered"]>=0
            assert math.isclose(sum(x["detailed"].values()),x["covered"])
            assert math.isclose(x["covered"]+x["uncovered"],x["wall"])
        blocks=row["by_block"]
        for block in blocks.values():
            layer_us=block["per_layer_attention_us"]
            assert len(layer_us)==48 and min(layer_us)>0
            assert math.isclose(sum(layer_us)*.001,block["attention_ms"])
            if name!="w8a8":
                repair=block["per_layer_repair_us"]
                assert len(repair)==48 and min(repair)>=0 and math.isclose(sum(repair)*.001,block["ms"]["repair"])
                assert all(r<u for r,u in zip(repair,layer_us))
                selected=block["per_layer_select_us"]
                assert len(selected)==48 and all(len(q)==4 and min(q)>=0 for q in selected)
                assert sum(map(sum,selected))<=1000*block["ms"]["prepare"]+.01
        assert set(blocks)=={"P"+str(i+1) for i in range(ctx//8192)}
        t=row["ms"]["P"]
        assert math.isclose(sum(v["wall_ms"] for v in blocks.values()),t["wall"])
        assert math.isclose(sum(v["attention_ms"] for v in blocks.values()),t["events"]["attention"])
        for event,value in t["detailed"].items():
            assert math.isclose(sum(v["ms"].get(event,0) for v in blocks.values()),value)
        if name=="w8a8":
            for v in blocks.values():
                assert v["ms"]["attention"]==v["attention_ms"] and v["attention_ms"]>0
            assert "decode_device" not in row and "live_decode" not in row
            continue
        for k,x in blocks.items():
            dur=x["per_layer_device_us"]
            assert all(len(z)==48 for name,z in dur.items() if name!="order_peaks_vector")
            assert len(dur["order_peaks_vector"])<=48
            assert all(math.isfinite(q) and q>0 for z in dur.values() for q in z)
            assert sum(dur["quantize_vector"])<=1000*x["ms"]["pack"]+.01
            assert sum(dur["order_peaks_vector"])<=1000*x["ms"]["prepare"]+.01
            assert sum(dur["merge"]+dur["check"])<=1000*x["ms"]["flags"]+.01
        if name in ("prefix-live-io","prefix-live-local"):
            assert set(row["moves_us"])==set(blocks)
            for k,block in blocks.items():
                d=row["moves_us"][k]
                assert d["encode_cached_prefill_o_vector"]==block["per_layer_device_us"]["encode_prefill_o_vector"]
                assert ("_regroup" in d)==(int(k[1:])<=2)
                if "_regroup" in d:
                    assert min(d["_regroup"])>0 and len(d["_regroup"])==48
                    assert sum(d["_regroup"])<=1000*block["ms"]["prepare"]+.01
        checks=row["decode_device"]
        counters=checks["calls"]
        active=bool(checks["live"])
        assert checks["live"]==row.get("live_decode")
        assert counters.get("_count_native",0)==127*bool(row.get("decode_native_counts"))
        assert counters.get("encode_groups",0)==127*active
        assert counters["qk_reuse_query_staged"]==counters["page_weights_shared"]==48*127
        assert counters["merge_encode_o"]==48*127
        for front,dense in (("pv_live","pv_one_launch"),("live_bridge","bridge")):
            assert counters.get(front,0)==48*127*active
            assert counters.get(dense,0)==48*127*(not active)


def check_decode(run,f):
    assert run["tag"]=="untimed-decode" and run["done"]
    assert run["board"]==f["board"] and run["k640"]==f["k640"] and run["mode"]==f["mode"]
    assert run["live"]==f["live_decode"]
    assert set(run["cases"])==set(map(str,CONTEXTS))
    for n,s in run["cases"].items():
        assert s["graphs"]==127 and s["forced"]==128 and s["int8_qk"]==int(n)//8192*48
        assert set(s["layers"])=={"0","15","31","47"}
        for x in s["layers"].values():
            assert x["words"]==4096 and x["pages"]==int(n)//128+1 and x["token"]==int(n)+127
            for key in ("qk_l2","weights_l2","operand_l2","pv_l2","merged_pv_l2","end_l2","end_part_l2"):
                assert 0<=x[key]<.01,(n,key,x[key])


def check_expansion(original,ref):
    if optional("prefix_guard"):
        check_tags(read("prefix_guard"),ref["formal"]["board"])
    for key,full in (("prefix_policy_scout",False),("prefix_policy",True)):
        if optional(key):
            from prefix_policy import verify
            verify(read(key),full=full)
    if any(optional("prefix_"+kind) for kind in ("policy","ring","stride")):
        import first_pv_table
        assert Path(__file__).with_name("FIRST_PV.md").read_text(encoding="utf8")==first_pv_table.render()
    for evidence in ("prefix_ring","prefix_stride"):
        if not optional(evidence):
            continue
        from prefix_ring import CONFIGS,key_counts
        from prefix_stride import counts,CASES
        stride=evidence=="prefix_stride"
        ring=read(evidence)
        assert ring["board"]==ref["formal"]["board"]
        assert set(ring["blocks"])==set(SHORT)
        for n,r in ring["blocks"].items():
            assert r["load"]==key_counts(int(n))
            assert set(r["states"])==set(CASES if stride else CONFIGS)|{"base"}
            assert set(r["timing"])==set(r["exact"])
            assert "base" in r["exact"]
            assert r["states"]["base"]["binary"]==read("prefix_placement")["binary"]
            for k,v in r["states"].items():
                assert set(v["diff"])=={"dummy","upper","aug"}
                if stride:
                    w=192 if k=="base" else CASES[k][0]
                    assert v["grid"]==counts(int(n),w) and v["grid"]["tiles"]==r["load"]["tiles"]
                assert (not any(v["diff"].values()))==(k in r["exact"])
            samples(r["timing"])
    if optional("prefix_static"):
        d=read("prefix_static")
        assert d["board"]==ref["formal"]["board"]
        assert set(d["data"])==set(SHORT)
        for row in d["data"].values():
            assert row["exact"] and set(row["timing"])=={"order","check"}
            for series in row["timing"].values():
                assert set(series)=={"base8","static64","arg64"}
                samples(series)
    if optional("prefix_row"):
        from hashlib import sha256
        d=read("prefix_row")
        src=(Path(__file__).resolve().parents[3]/"src/lowbit_ops/backends/kunlun_p800/projection_o_cache.xpu")
        assert d["sources"]["row_interleaved"]==sha256(src.read_text().encode()).hexdigest()
        assert d["cached_elements"]==2048
        assert d["board"]==ref["formal"]["board"]
        assert set(d["data"])=={"8192","32768"}
        for x in d["data"].values():
            assert x["elements"]==2**25 and x["scales"]==8192 and x["exact"]
            assert set(x["timing"])=={"stock"}|{f"{k}_{n}" for n in (32,64,128,256)
                                                    for k in ("ref","cached","interleave")}
            samples(x["timing"])
    if optional("prefix_regroup"):
        from hashlib import sha256
        cfg=read("prefix_regroup")
        assert cfg["board"]==ref["formal"]["board"]
        src=(Path(__file__).resolve().parents[3]/"src/lowbit_ops/backends/kunlun_p800/native/prefix_regroup.xpu").read_bytes().replace(b"\r\n",b"\n")
        assert cfg["source"]==sha256(src).hexdigest()
        for n in SHORT:
            a=cfg["data"][n]
            assert a["rows"]==262144 and a["q_elements"]==33554432
            assert a["permutations"]==3 and a["exact"]
            assert set(a["timing"])=={"metadata","full"}
            for stage in a["timing"].values():
                assert set(stage)=={"stock","8","16","32","64","128"}
                samples(stage)
    for tag in ("prefix_map","prefix_logical"):
        if not optional(tag):
            continue
        cfg=read(tag)
        assert cfg["board"]==ref["formal"]["board"]
        for n in SHORT:
            a=cfg["data"][n]
            assert a["rows"]==262144 and a["exact"]
            assert {"steps","transpose","separate","stack"}.issubset(a["timing"])
            samples(a["timing"])
    if optional("prefix_region"):
        cfg=read("prefix_region")
        assert cfg["board"]==ref["formal"]["board"]
        for n in SHORT:
            a=cfg["data"][n]
            assert a["rows"]==262144 and a["forward_inverse_verified"]
            samples(a["timing"])
    if optional("prefix_risk"):
        cfg=read("prefix_risk")
        assert cfg["board"]==ref["formal"]["board"]
        for n in SHORT:
            a=cfg["data"][n]
            assert set(a)=={"real","safe","sparse","all"}
            assert a["safe"]["nonzero"]==0<a["sparse"]["nonzero"]<a["all"]["nonzero"]
            for row in a.values():
                assert row["exact"]
                samples(row["timing"])
    if optional("prefix_qk_pages"):
        a=read("prefix_qk_pages")
        assert a["board"]==ref["formal"]["board"] and a["repeats"]==32
        assert set(a["results"])=={"65536","67584","131072"}
        for v in a["results"].values():
            assert v["words"]==1064960 and set(v["timing"])=={"1","2","4","5"}
            samples(v["timing"])
            for k in ("exact_labels","random_diff"):
                for pages,series in v[k].items():
                    assert len(series)==16 and all(0<=s<=v["words"] for s in series)
                    assert bool(max(series))==(pages=="10")
    if optional("prefix_rect"):
        rows=read("prefix_rect")
        assert rows["board"]==ref["formal"]["board"]
        assert decode_screen(rows)
        for a in rows["cases"].values():
            assert "qk_group_2" not in a["loop_diffs"] and a["timing"]["qk_group_2"]["us"]>0
    if optional("prefix_edge"):
        io=read("prefix_edge")
        assert io["board"]==ref["formal"]["board"] and io["done"]
        for k in SHORT:
            group=io["data"][k]
            assert group["exact"] and group["rows"]==262144 and group["elements"]==33554432
            for key in ("q","o"):
                rec=group["results"][key]
                assert set(rec)=={f"{key}_{panel}_{size}" for panel in ((0,4,8) if key=='q' else (0,4)) for size in (256,512,1024,2048,4096)}
                samples(rec)
    negative=read("prefix_negative_decode")
    assert not negative["valid"] and any(s.startswith("PX_MATCH random_8319 [29694,")
                                       for s in negative["checks"])
    if optional("prefix_decode"):
        for row in read("prefix_decode")["tests"].values():
            assert row["raw"]["board"]==ref["formal"]["board"]
            assert decode_screen(row["raw"])==row["estimates"]
    if not optional("prefix_retest"):
        return
    data=read("prefix_retest")
    original=dict(original)
    for name in sorted(data["raw"],key=lambda x:x!="prefix-stream"):
        if name not in original:
            proof=read(name.replace("-","_"))
            if name=="prefix-count":
                f=proof["formal"]
                assert f["decode_native_counts"]==2
                # Identical Prefill artifacts. Keep the actual 144/191 checks
                # of the counter experiment, without copying device timings.
                for key in ("board","layout_proof","k640","early_sha","sampler_sha"):
                    assert f[key]==original["prefix-stream"]["formal"][key]
                assert all(s["verified_full_writes"] and s["pytorch"]["l2"]<.01
                           for s in proof["tail"].values())
            else:
                check_boundary(proof,ref)
            original[name]=proof
            if name.startswith("prefix-live"):
                live=proof["formal"]["live_decode"]
                assert live["plans"]==live["counts"]==2
                assert live["bridge"]==live["calls"]==96
                if name in ("prefix-live-pair","prefix-live-wide"):
                    assert live["mode"]==3 and live["pairs"]==96
                    assert live["plan"]==["dense2",1,49,64]
    assert compare(data["raw"],original)==data["report"]
    if optional("prefix_fixed_events"):
        from fixed_events import verify
        pairs=read("prefix_fixed_events")
        verify(pairs,{k:read(k.replace("-","_"))["formal"] for k in pairs})
    if optional("prefix_switch"):
        from width_score import verify
        pair=read("prefix_live_pair")["formal"]
        wide=read("prefix_live_wide")["formal"]
        switch=read("prefix_switch")
        assert switch["summary"]==verify(switch["trace"],pair,wide)
    combined=data["raw"]
    if optional("prefix_transfer"):
        expanded=read("prefix_transfer")
        combined=expanded["raw"]
        added={"prefix-live-io"}
        if "prefix-live-local" in combined:
            added.add("prefix-live-local")
            local=read("prefix_live_local")
            check_boundary(local,ref)
            assert local["formal"]["prefix_io"]==[0,96,192]
            for key,part in local["four-0"]["by_context"].items():
                assert part.get("short_io",{})==({"prefill_local_regroup":2} if key in SHORT else {})
            original["prefix-live-local"]=local
        assert set(combined)==set(data["raw"])|added
        assert all(v==combined[k] for k,v in data["raw"].items())
        io=read("prefix_live_io")
        check_boundary(io,ref)
        for k,row in io["four-0"]["by_context"].items():
            issued=row.get("short_io",{})
            assert issued==({"prefill_local_regroup":2,"prefill_scale_layout":2} if k in SHORT else {})
        original["prefix-live-io"]=io
        if "prefix-live-local" in combined:
            for field in ("k640","early_sha","sampler_sha","pv_dispatch","layout_proof"):
                assert local["formal"][field]==io["formal"][field]
            a,b=(x["formal"]["prefix_io_sha256"] for x in (local,io))
            assert set(a)==set(b) and {k for k in a if a[k]!=b[k]}=={"p800_pv_config.hpp"}
            if optional("prefix_numeric_local"):
                check_decode(read("prefix_numeric_local"),combined["prefix-live-local"])
            for suffix,span in (("",8192),("_full",32768)):
                label="prefix_profile_local"+suffix
                if optional(label):
                    check_trace(label,combined,span)
        assert compare(combined,original)==expanded["report"]
        src=Path(__file__).resolve().parents[3]/"src/lowbit_ops/backends/kunlun_p800"
        from hashlib import sha256
        for name,sha in io["formal"]["prefix_io_sha256"].items():
            if name=="p800_pv_config.hpp":
                # The selector writes this header in the isolated build.
                continue
            root=src if name.startswith("shared/") else src/("native" if name.endswith(".xpu") else "prefill")
            assert sha256((root/Path(name).name).read_text().encode()).hexdigest()==sha
        for label,ctx in (("prefix_profile_io",8192),("prefix_profile_io_full",32768)):
            if optional(label):
                check_trace(label,combined,ctx)
        if optional("prefix_moves"):
            from width_score import verify
            moves=read("prefix_moves")
            assert moves["summary"]==verify(moves["trace"],original["prefix-live-wide"]["formal"],io["formal"])
        if optional("prefix_numeric_io"):
            check_decode(read("prefix_numeric_io"),combined["prefix-live-io"])
    if optional("prefix_curve"):
        import token_curve
        doc=read("prefix_curve")
        assert doc["summary"]==token_curve.analyze(doc["raw"],original,combined)
        assert (Path(__file__).with_name("CURVE.md").read_text(encoding="utf8")==token_curve.report(doc))
    if optional("prefix_reverse"):
        other=read("prefix_reverse")
        assert compare(other["raw"],original)==other["report"]
        assert set(other["raw"])==set(data["raw"])
        for key,run in other["raw"].items():
            assert run["rows"]!=data["raw"][key]["rows"]
    for tag,n in (("prefix_profile_live",8192),("prefix_profile_full",32768)):
        if optional(tag):
            check_trace(tag,data["raw"],n)
    if optional("prefix_profile_live") and optional("prefix_profile_full"):
        import length_profile_table
        assert Path(__file__).with_name("PROFILE.md").read_text(encoding="utf8")==length_profile_table.render()
    if optional("prefix_numeric_live"):
        check_decode(read("prefix_numeric_live"),data["raw"]["prefix-live"])
    if optional("prefix_numeric_wide"):
        check_decode(read("prefix_numeric_wide"),data["raw"]["prefix-live-wide"])
    if optional("prefix_logits"):
        proofs=read("prefix_logits")
        base=proofs["early-flags"]
        for k,run in proofs.items():
            assert verify_logits(base,run)>=4*128
            fixed=combined[k]
            assert run["board"]==fixed["board"] and run["short"]==fixed["short"]
            assert run["k640"]==fixed["k640"] and run.get("live_decode")==fixed.get("live_decode")
    if optional("prefix_lead"):
        import lead_score
        lead=read("prefix_lead")
        assert lead["summary"]==lead_score.summarize(
            lead["trace"],read("prefix_live_local")["formal"],read("prefix_logits")["prefix-live-local"])
        assert Path(__file__).with_name("LEAD.md").read_text(encoding="utf8")==lead_score.table(lead)
    if optional("prefix_scale_gaps"):
        import scale_trace
        assert Path(__file__).with_name("SCALE.md").read_text(encoding="utf8")==scale_trace.table(read("prefix_scale_gaps"))
    if optional("prefix_vendor_layers"):
        import vendor_layers
        assert Path(__file__).with_name("ATTENTION.md").read_text(encoding="utf8")==vendor_layers.table(read("prefix_vendor_layers"))
    if optional("prefix_pilot"):
        import pilot_checks
        assert Path(__file__).with_name("PILOT.md").read_text(encoding="utf8")==pilot_checks.render()
    if optional("prefix_prior_budget"):
        import panel_budget
        assert read("prefix_prior_budget")==panel_budget.prior(read("stage_ledger"))
    if optional("prefix_qa"):
        audit=read("prefix_qa")
        assert len(audit["meta"])==384*4
        assert all(len(t["samples"])==384*4 for t in audit["measure"].values())
        attested={r["meta"]["input_hash"]:r["meta"]["domain"]
                  for r in read("stage_ledger")["observations"]}
        assert {a[2]:a[1] for a in audit["meta"]}==attested
        for i in range(384):
            rows=audit["meta"][i*4:i*4+4]
            assert {r[0] for r in rows}=={i} and {r[3] for r in rows}==set(CONTEXTS)
            assert len({r[2] for r in rows})==1
            assert all(r[2]==r[4] for r in rows if r[3]==32768)
        assert calculate_qa(audit["meta"],audit["measure"])==audit["results"]
        if optional("prefix_answers"):
            import answer_timing
            obs=read("prefix_answers")
            assert answer_timing.summarize(obs,audit)==obs["summary"]
            assert Path(__file__).with_name("ANSWERS.md").read_text(encoding="utf8")==answer_timing.table(obs["summary"])
            import answer_depth
            depth=answer_depth.analyze(audit,obs,read("prefix_ci")["groups"])
            assert Path(__file__).with_name("ANSWER_DEPTH.md").read_text(encoding="utf8")==answer_depth.table(depth)
        if optional("prefix_qa_clocks"):
            from timed_qa import report as clocks
            assert Path(__file__).with_name("COST.md").read_text(encoding="utf8")==clocks(audit,read("prefix_qa_clocks"))
        if optional("prefix_budget"):
            import panel_budget
            stat=read("prefix_budget")
            assert stat==panel_budget.diagnostics(audit)
            assert Path(__file__).with_name("BUDGET.md").read_text(encoding="utf8")==panel_budget.tables(stat)
        if optional("prefix_ci"):
            from panel_precision import analyze
            grouped=read("prefix_ci")
            assert json.loads(json.dumps(analyze(audit,grouped["groups"])))==grouped["analysis"]


def main():
    assert __debug__, "Assertions are required"
    original=read("stage_fixed")["evidence"]
    ref=original["early-flags"]
    check_probes(ref)
    panel=read("prefix_lengths")
    assert compare(panel["raw"],original)==panel["report"]
    candidate=read("prefix_stream")
    check_boundary(candidate,ref)
    check_expansion(original,ref)
    if (Path(__file__).resolve().parents[1]/"evidence/prefix_live_local.json").is_file():
        import summary_tables
        report=(summary_tables.root/"REPORT.md").read_text(encoding="utf8")
        assert report==summary_tables.render(report)
    import length_tables
    assert Path(__file__).with_name("RESULTS.md").read_text(encoding="utf8")==length_tables.render()
    print("prefix: matched inputs, dispatch, 18 routes, 4 physical orders, full compact/PV references")


if __name__=="__main__":
    main()
