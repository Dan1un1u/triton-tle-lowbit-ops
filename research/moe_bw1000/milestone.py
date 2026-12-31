"""Combine stripped reports from ONE candidate build. No raw requests required.

The profiler is a separate pass. The share of request time is an estimate.
The Decode boundary ends at the weighted eight-expert reduction. It excludes
the next fused hidden QKV, which is shown separately. PMC durations are
from uninstrumented graphs, not the sum of profiling passes.
"""
import argparse
import json
from math import fsum
from pathlib import Path
from statistics import fmean

from flow import R,D,H,MIB,tensor

SELECTION=("p_u1","p_top8","p_issue","p_duet")

# Use compensated summation for the archived local ledgers, including the
# M235 traffic budget. The M260 worker and new runs use left-to-right sums.
# Select by the pinned revision, never by inspecting the expected result.
COMPENSATED_STUDIES = frozenset({
    "117faadb6333591aef5cc00f4707bd315e92bd8e",  # M118
    "1a2ac052273b7897558ca06e9ef1e9d99ebf0506",  # M140
    "ea4b216dd7e26e90bc12cfb0018094a854e74032",  # M183
    "707a3b8d58ee7b8eccfae081f4ad2b1665376da1",  # M183r
    "4c0f8063560c0a83c4ea761481018ffe1e82eaf2",  # M235
})


def trace_sum(values):
    """Reproduce the worker's left-to-right binary64 additions on any Python.

    Python 3.12 changed built-in sum for floats. Match the pinned chart and
    accounting records without rounding or relaxing any evidence checks.
    """
    total = 0.0
    for value in values:
        total += value
    return total


def timings(pair,trace):
    assert pair["commit"]==trace["study"] and pair["source"]==trace["requests"]
    reduce_ms = fsum if trace["study"] in COMPENSATED_STUDIES else trace_sum
    assert not pair["natural"] and pair["graph_replays"]==127
    assert list(trace["arms"])==list(pair["summary"]) and len(trace["arms"])==2
    left,right=pair["summary"]
    assert left=="s296" and right.endswith("+cross")
    result={}
    for key,arm in trace["arms"].items():
        p,d=arm["prefill"],arm["decode"]
        assert len(p["chunk_ms"])==4 and d["n"]==127
        assert d["nodes"]==436
        pf={n:v["sum_ms"] for n,v in p["components"].items()}
        dc={n:v["sum_ms"] for n,v in d["components"].items()}
        for n in ("router_norm","gate","tail"):
            assert d["components"][n]["count"]==48*127
        assert d["components"]["hidden"]["count"]==47*127
        dc["other_graph_nodes"]=d["intervals"]["union"]["sum_ms"]-reduce_ms(dc.values())
        # No addition across concurrent counters. Components below are disjoint
        # kernel launches on the same stream. Check overlap separately.
        span=d["intervals"]["span"]["sum_ms"]
        assert 0<=d["intervals"]["idle"]["sum_ms"]<.01*span and dc["other_graph_nodes"]>0
        gates=reduce_ms(dc[n] for n in ("gate","tail","router_norm"))
        wall={k[:-2]:v*1000 for k,v in pair["summary"][key]["mean"].items()}
        result[key]=dict(
            fixed_mean_ms=wall,prefill_ms=pf,decode_ms=dc,decode_device_span_ms=span,
            decode_intergraph_instrumented_ms=d["intervals"]["between"]["sum_ms"],
            prefill_core_share=pf["router_to_norm_span"]/wall["prefill"],
            prefill_inclusive_share=pf["whole_span"]/wall["prefill"],
            decode_nodes_share=gates/wall["decode"],decode_nodes_graph_share=gates/span,
            request_inclusive_share=(pf["whole_span"]+gates)/wall["wall"])
    assert len({a["decode"]["other_nodes"] for a in trace["arms"].values()})==1
    if pair.get("decode_capture",{}).get("overrides"):
        assert len({a["decode"]["signature"] for a in trace["arms"].values()})==2
    a,b=result.values()
    diff={n:{k:v-b[n][k] for k,v in a[n].items()}
          for n in ("fixed_mean_ms","prefill_ms","decode_ms")}
    return dict(study=pair["commit"],bus=pair["bus"],arms=result,saved_ms=diff)


def external_wave(op):
    """Optional stand-alone FP16 -> codes and scale -> FP16 measurement."""
    rows=op["site_checks"].values()
    records=[r["vendor"].get("boundary_binaries",{}).get("wave_restore") for r in rows]
    timed=op["timing"]["vendor/runs/swiglu"]["entries"]
    if not any(records):
        assert "wave_restore" not in timed
        return None
    first=records[0]
    assert first and len(records)==4 and all(x==first for x in records)
    assert first["bytes"]==288*1024**2 and first["blocks"]==4 and first["lds"]==16384
    modes={"combined_four":17,"affine_mix_four":19,"direct_four":20,"direct_mix_four":21}
    assert first["mode"]==modes[first["name"]]
    for k in ("source","sha256","isa"):
        assert len(first[k])==64 and all(c in "0123456789abcdef" for c in first[k])
    finite=first["finite"]
    assert finite["gates"]==63488 and finite["codes"]==31743*255+1
    if first["mode"] in (19,21):assert finite["mix_errors"]==0
    if first["mode"] in (20,21):assert finite["unsafe"]==0
    assert all(r["vendor"]["l2"]["swiglu_wave_restore_l2_to_verified"]==0 for r in rows)
    assert "wave_restore" in timed and "restore16" in timed
    return first


def vendor(op,arm,*,materialized=False):
    t=op["timing"]
    if "vendor/runs/gate" not in t: return {}
    rows=op["site_checks"].values()
    assert all(r["vendor"]["solution"]=="13001+23001" for r in rows)
    endpoints={"gate":"adaptive","swiglu":"restore16","down":"panel16",
               "moe":arm,"routed":arm}
    if external_wave(op):
        endpoints["swiglu"]="wave_restore"
    if materialized:
        endpoints.update(gate="wide_padded",down="panel16_group")
    if arm in SELECTION[1:]:
        assert set(op["selection_edge"])=={"concentrated","balanced","rotating","ties","wide"}
        assert all(case["diff"]==[0]*8 for case in op["selection_edge"].values())
        endpoints["scores"]=arm
    out={}
    for key,impl in endpoints.items():
        trials=t["vendor/runs/"+key]["entries"]
        candidate=trials[impl]
        base=trials["fp16"]
        ratios=[x/y for x,y in zip(base["median_us"],candidate["median_us"])]
        assert len(ratios)==4==len(rows)
        # Never report codes-only as faster than an external FP16 result.
        ref={"gate":"gate","swiglu":"same_restored","down":"down"}.get(key,key+"_"+arm)
        worst=max(r["vendor"]["l2"][ref] for r in rows)
        assert worst<.01
        if key in ("gate","down","swiglu"):
            assert not any(r["vendor"]["l2"][key+"_"+impl+"_l2_to_verified"] for r in rows)
        out[key]=dict(implementation=impl,vendor_us=fmean(base["median_us"]),
                      ours_us=fmean(candidate["median_us"]),worst_l2=worst,
                      ratio=fmean(base["median_us"])/fmean(candidate["median_us"]),
                      site_ratio=ratios)
    return out


def replay(op,pmc,arm):
    assert op["study"]==pmc["study"] and op["fixture"]==pmc["index"]
    sites=op["site_checks"]
    assert set(sites)=={"0","60","120","191"}
    assert all(v["checks"][arm]["exact"] and v["timed_output_exact"] for v in sites.values())
    worst=max(v["checks"][arm]["output_l2"] for v in sites.values())
    assert worst<.01
    case=str(pmc["case"])
    real=sites[case]["load"]["128"]
    if arm=="p_duet" and "wave_budget" in op:
        from ffn_budget import verify_encoder_counters
        verify_encoder_counters(op,pmc["kernels"]["encode_p_duet"])
    entry={}
    for name in ("gate","encode","down","mix"):
        rd,wr=tensor(name,real["empty"])
        changed_code=name=="encode" and op["binaries"][arm][name]!=op["reference"][name]
        if changed_code:
            from ffn_encoder_live import validate as verify_encoder
            assert arm=="p_duet"
            verify_encoder(op)
        variants=["s296",arm] if name in ("gate","down") or changed_code else ["s296"]
        for v in variants:
            key=name if v=="s296" else name+"_"+v
            node=pmc["kernels"][key]
            assert op["binaries"][v][name]["sha256"]==node["sha256"]
            res=node["reported"]
            val=entry[key]=dict(us=node["us"],logical_read_MiB=rd/MIB,logical_write_MiB=wr/MIB,
                read_MiB=node["read_MiB"],write_MiB=node["write_MiB"],device_GBs=node["GBs"],
                logical_GBs=(rd+wr)/node["us"]/1000,resources=res,
                waves=node["waves"],cache_hit_fraction=node.get("tcc_hit_fraction"))
            if "ceiling" in node:
                cap=node["ceiling"]
                assert cap["program"]==node["sha256"] and cap["grid_waves"]==val["waves"]
                val["ceiling"]=cap
            if name in ("gate","down"):
                useful=(4 if name=="gate" else 2)*R*D*H
                val["useful_TOPs"]=useful/node["us"]/1e6
    subgraphs={label:{v:q["mean_of_medians_us"] for v,q in op["timing"][label]["entries"].items()
                      if v in ("s296",arm)} for label in ("experts","from_topk") if label in op["timing"]}
    if arm in SELECTION[1:]:
        subgraphs["from_logits"]={v:q["mean_of_medians_us"] for v,q in
                                   op["timing"]["from_logits"]["entries"].items()}
        assert set(subgraphs["from_logits"])==set(SELECTION[:SELECTION.index(arm)+1])
        if arm in SELECTION[2:]:
            from ffn_issue_live import validate
            validate(op["gate_issue"],op["binaries"])
            if arm=="p_duet":
                from ffn_duet_live import validate as down
                down(op["down_issue"],op["binaries"])
    return dict(site=case,rank=0,peak_relative_l2=worst,on_device=entry,graph_us=subgraphs,
        external_fp16=vendor(op,arm),
        first_use_s={n:v.get("first_use_s") for n,v in sites.items()})


def combine(pair,trace,op,pmc,decode=None):
    _,arm=pair["summary"]
    result=timings(pair,trace)
    assert result["study"]==op["study"] and result["bus"]==op["bus"]
    result["prefill_lab"]=replay(op,pmc,arm.removesuffix("+cross"))
    if decode:
        assert decode["study"]==result["study"] and decode["bus"]==result["bus"]
        assert decode["index"]==op["fixture"]
        live=pair["decode_capture"]["overrides"]
        writer="ffn_rank"
        if decode.get("product_mode"):
            writer="ffn_product"
            assert live["gate"]["kernel_mode"]==decode["product_gate"]==13
            assert live["tail"]["mode"]==decode["product_mode"]==164
            assert decode["packed_mode"]==64 and decode["poison_checks"]==12
            assert set(decode["projection"])>={"productgate","producttail"}
            graph=trace["arms"][arm]
            assert graph["decode"]["handoff"]==dict(
                gate="selected_mv<2,0,5,4>",tail="tail16<60,4,5,272>",sites_each=6096)
            if arm.removesuffix("+cross") in SELECTION[1:]:
                assert graph["prefill"]["counts"]["select8_with_histogram"]==192
        else:
            assert live["tail"]["mode"]==decode["packed_mode"]
        for component,library in (("gate",writer),("tail","ffn_tail")):
            assert live[component]["library"]==decode["compiled"][library]
        result["decode_lab"]=decode["projection"]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("tag",help="Lab stem, e.g. m118")
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    def read(suffix):
        return json.loads((a.directory/(a.tag+suffix+".json")).read_bytes())
    combined=combine(*(read(t) for t in ("ab","ab-timing","op-op","-pmc","-dpmc")))
    a.dest.write_text(json.dumps(combined,indent=1,allow_nan=False)+"\n",encoding="utf8")
