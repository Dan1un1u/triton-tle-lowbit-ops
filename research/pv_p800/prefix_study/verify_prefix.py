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


def check_expansion(original,ref):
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
    assert compare(data["raw"],original)==data["report"]
    if optional("prefix_logits"):
        proofs=read("prefix_logits")
        base=proofs["early-flags"]
        for k,run in proofs.items():
            assert verify_logits(base,run)>=4*128
            fixed=data["raw"][k]
            assert run["board"]==fixed["board"] and run["short"]==fixed["short"]
            assert run["k640"]==fixed["k640"] and run.get("live_decode")==fixed.get("live_decode")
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
    print("prefix: matched inputs, dispatch, 18 routes, 4 physical orders, full compact/PV references")


if __name__=="__main__":
    main()
