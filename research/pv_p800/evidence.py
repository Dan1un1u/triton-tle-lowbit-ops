"""Audit matched runs and export small, de-identified evidence.

All comparisons use separate prepared directories. 内部 stock/candidate 是路由
开关。任何不同 UUID 的数据不会合并成同卡 A/B。
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import median, mean

STEM="p800_history_640_depth3"
SHORT="p800_critical_early_kv"
FROZEN="9c173181dcf7bf0170a0f73b77e68204ceeb4c900d0cb25433ddefbd245aec55"
METRICS=("prefill_s","decode_s","wall_s")
LONG={"24576":96,"32768":96}
EARLY={"8192":48,"16384":48}
DOMAINS={"hotpot":192,"squad":96,"lookup":96}


def read(path):
    return json.loads(path.read_bytes())


def ident(value):
    return sha256(value.encode()).hexdigest()[:12]


def verify_options(x):
    assert x["completed"]
    assert (x["input_tokens"],x["output_tokens"])==(32768,128)
    assert x["effective_graph_mode"]=="FULL_DECODE_ONLY"
    cfg=x["options"]
    for name,want in dict(max_num_seqs=1,tensor_parallel_size=1,max_num_batched_tokens=8192,
                          enable_chunked_prefill=True,enable_prefix_caching=False,enforce_eager=False).items():
        assert cfg[name]==want,(name,cfg[name])
    return ident(x["device_uuid"])


def validate_history(record,sha):
    assert record["long_mixed_launches"]==LONG
    assert record["long_history_binaries"]==dict.fromkeys(LONG,STEM)
    assert record["long_history_sha256"]==dict.fromkeys(LONG,sha)


def percentile(values,q):
    series=sorted(values)
    x=q*(len(series)-1)
    i=int(x)
    return series[i]+(x-i)*(series[min(len(series)-1,i+1)]-series[i])


def dispatch_sample(row):
    check=row.get("pv_dispatch")
    if check is None:
        return None
    assert set(check)==set(LONG)
    for value in check.values():
        assert value["page_gain"] in (0,48)
        if value["policy"]:
            assert len(value["per_layer"])==48 and all(len(r)==4 for r in value["per_layer"])
    assert check["24576"]==check["32768"]
    if check["32768"].get("merge",0):
        assert check["32768"]["merge"]==1
        merges={int(ctx):hits for ctx,hits in row["repair_merges"].items()}
        calls={int(ctx):hits for ctx,hits in row["prefill_repair_copy"]["calls"].items()}
        assert set(merges)=={8192,16384,24576,32768}
        assert {c:n for c,n in merges.items() if n}==calls
        if check["32768"].get("targeted",0):
            selected={int(ctx):hits for ctx,hits in row["repair_targeted"].items()}
            assert set(selected)=={24576,32768}
            assert all(0<=hits<=merges[c] for c,hits in selected.items())
    return check["32768"]


def fixed(path):
    (src,)=path.glob("results/*.json") if not (path/"device-route-verified-summary.json").exists() else [path/"results/split-decode-query-scales-fused.json"]
    x=read(src)
    board=verify_options(x)
    custom=x["arm"]=="portable"
    samples=x["samples"]
    result=dict(board=board,version=x["vllm"],source=sha256(src.read_bytes()).hexdigest(),
                request=x["input_sha256"],mode=x["effective_graph_mode"])
    sha=FROZEN
    if custom:
        summary=read(path/"device-route-verified-summary.json")
        if (path/"k640-build.json").exists():
            sha=read(path/"k640-build.json")["binary"]
        if "layout_proof" in x or "layout_proof" in summary:
            layouts = x["layout_proof"]
            assert layouts == summary["layout_proof"]
            controls, checks = layouts["stock"], layouts["candidate"]
            assert len(controls)==len(checks)==len({r["page_order_sha256"] for r in controls})==4
            for i,(a,b) in enumerate(zip(controls,checks)):
                assert a["pages"]==b["pages"]==257 and a["slot"]==b["slot"]==i
                assert a["page_order_sha256"]==b["page_order_sha256"] and len(b["page_order_sha256"])==64
                assert a["logits"]["rows"]==128 and len(a["logits"]["full_logits_sha256"])==64
                assert b["routes"]==dict(calls=192,checks=192)
                assert b["logits"]==dict(rows=128,max_relative_l2=0,different_logit_rows=0,different_argmax_rows=[])
            result["layout_proof"]=layouts
        assert len(samples)==18 and Counter(i["projection_arm"] for i in samples)=={"stock":9,"candidate":9}
        for row in samples:
            validate_history(row,sha)
            assert row["early_kv_launches"]==EARLY and row["persistent_event_launches"]==EARLY
            assert row["audit"]["portable_prefill_dispatch"]["prefill_native_int8_qk"]==192
        chosen=dispatch_sample(samples[0])
        assert all(dispatch_sample(sample)==chosen for sample in samples)
        if chosen is not None:
            result["pv_dispatch"]=chosen
        result.update(k640=sha,audited_rows=len(samples),launches_per_request=LONG,
                      early_per_request=EARLY,internal_route="candidate")
        for key,filename in (("early_sha",SHORT+".xpubin"),("loaded_sha","long_variant/"+STEM+".xpubin")):
            if (path/filename).is_file():
                result[key]=sha256((path/filename).read_bytes()).hexdigest()
        if "loaded_sha" in result:
            assert result.pop("loaded_sha")==sha
        if "decode_native_counts" in x:
            assert x["decode_native_counts"]==2
            result["decode_native_counts"]=2
        if "live_decode_capture" in x:
            live=x["live_decode_capture"]
            assert live["bridge"]==live["calls"]==96
            assert live["plans"]==live["counts"]==2
            if live["mode"]==3:
                assert live["plan"]==["dense2",1,49,64] and live["pairs"]==96
                result["prefill_inputs_sha256"]={name:sha256((path/name).read_bytes()).hexdigest()
                    for name in ("cohort_vector.xpu","cohort_buckets.py","prefill_vector_guard.xpu",
                                 "vector_guard_raw.py","quantize_query_vector_raw.xpu","q_pack_vector.py")}
                header=path/"p800_pv_config.hpp"
                modes=[b for b in (7,6) if header.exists() and f"#define PV_PREFIX_IO {b}" in header.read_text().splitlines()]
                if modes:
                    assert len(modes)==1
                    expected=[96 if modes[0]&1 else 0,96,192]
                    counters=("prefill_scale_layout","prefill_local_regroup","prefill_o_half_row")
                    for row in samples:
                        dispatch=row["audit"]["portable_prefill_dispatch"]
                        assert [dispatch.get(k,0) for k in counters]==expected,dispatch
                    result["prefix_io"]=expected
                    files=["p800_pv_config.hpp","cohort_plan_position64.py","pv_features.py",
                           "regroup_local.py","regroup_payload.py","prefix_regroup.xpu"]
                    files+=["shared/backends/kunlun_p800/"+name for name in
                            ("projection_quant.py","projection_quant_payloads.py","projection_o_cache.xpu")]
                    result["prefix_io_sha256"]={name:sha256((path/name).read_bytes()).hexdigest()
                                                 for name in files}
            result["live_decode"]=live
        sampler=path/"px_sample_pipe.xpubin"
        if sampler.is_file() and any(r.get("direct_query_native_launches") for r in samples):
            assert all(r["direct_query_native_launches"]==EARLY for r in samples)
            result.update(sampler_sha=sha256(sampler.read_bytes()).hexdigest(),direct_per_request=EARLY)
        values=[r for r in samples if r["projection_arm"]=="candidate"]
        truth=summary["medians_s"]["candidate"]
    else:
        assert len(samples)>=5
        values=samples
        truth=x["median"]
    for r in samples:
        assert r["output_token_sha256"]==x["output_sha256"]
        a=r["audit"]
        assert a["graph_replays"]==127 and a["frozen_output_steps"]==128 and not a.get("natural_sampling")
        assert a["scheduled_items"] in ([8192]*4+[1]*127,[8192]*4+[1]*127+[0])
    med={k:median(r[k] for r in values) for k in METRICS}
    assert all(abs(med[k]-truth[k])<1.e-8 for k in METRICS)
    result.update(n=len(values),medians=med,seconds=[[r[k] for k in METRICS] for r in values])
    if custom:
        result["repairs_median"]={ctx:median(s["prefill_repair_copy"]["windows"].get(ctx,0)
                                            for s in values) for ctx in (*EARLY,*LONG)}
    return result


def quality(data):
    assert Counter(a["domain"] for a in data)==DOMAINS
    result={}
    for domain,count in DOMAINS.items():
        rows=[a for a in data if a["domain"]==domain]
        metric="fields" if domain=="lookup" else "token_f1"
        result[domain]=dict(exact=sum(int(a["score"]["correct"]) for a in rows),count=count,
                            **{metric:mean(a["score"][metric] for a in rows)})
    return dict(domain=result,equal_task=mean(t["exact"]/t["count"] for t in result.values()),
                micro=mean(int(a["score"]["correct"]) for a in data),
                no_eos=sum(a["score"]["response_tokens"]==128 for a in data))


def natural(src):
    x=read(src)
    board=verify_options(x)
    assert not x.get("switchback"), "Diagnostic crossover, not an independent benchmark"
    assert not x.get("repeat_without_switch") and not x.get("drain_experiment"), "Repeated diagnostic"
    assert not x.get("untimed_qa_check"), "QA tensor capture cannot be timed"
    assert not x.get("untimed_pv_shadow"), "Extra full-layer launches, not a timing arm"
    assert x["natural"] and not x.get("captured") and not x.get("probe")
    s=x["samples"]
    assert len(s)==384 and len(set(r["input_hash"] for r in s))==384
    assert all(r["graph_replays"]==127 for r in s)
    assert all((r["shard"],r["index"])==divmod(i,64) for i,r in enumerate(s))
    result=dict(board=board,version=x["vllm"],source=sha256(src.read_bytes()).hexdigest(),n=len(s),
                mode=x["effective_graph_mode"],quality=quality(s))
    if "restart_record" in x:
        result["restart_record"]=x["restart_record"]
    if x["arm"]=="portable":
        sha=s[0]["long_history_sha256"]["32768"]
        for row in s:
            validate_history(row,sha)
            assert row["qk_calls"]==192
        chosen=dispatch_sample(s[0])
        assert all(dispatch_sample(sample)==chosen for sample in s)
        if chosen is not None:
            result["pv_dispatch"]=chosen
            if chosen.get("merge"):
                result["merges"]=dict((ctx,sum(x["repair_merges"][ctx] for x in s)) for ctx in s[0]["repair_merges"])
                if chosen.get("targeted"):
                    result["repair_targeted"]={c:sum(x["repair_targeted"][c] for x in s) for c in LONG}
                    if len(s)>=384:
                        assert all(result["repair_targeted"].values())
        result["k640"]=sha
    result["medians"]={k:median(r[k] for r in s) for k in METRICS}
    result["means"]={k:mean(r[k] for r in s) for k in METRICS}
    result["p95"]={k:percentile((r[k] for r in s),.95) for k in METRICS}
    return result,s


def delta(base,trial,seed=800,rounds=5000):
    # Resample matched item deltas within each domain. Distinct requests are
    # the observational units. This does not account for temporal drift.
    rng=Random(seed)
    assert [r["input_hash"] for r in base]==[r["input_hash"] for r in trial]
    signs={k:[] for k in DOMAINS}
    for u,v in zip(base,trial):
        assert u["domain"]==v["domain"]
        signs[u["domain"]].append(int(v["score"]["correct"])-int(u["score"]["correct"]))
    speed={k:sum(r[k] for r in base)/sum(r[k] for r in trial) for k in METRICS}
    def boot():
        return sum(sum(rng.choices(vals,k=len(vals)))/len(vals) for vals in signs.values())/3.
    z=[boot() for _ in range(rounds)]
    return dict(equal_task_change=mean(mean(s) for s in signs.values()),
                paired_ci95=[percentile(z,.025),percentile(z,.975)],
                wins=sum(t.count(1) for t in signs.values()),losses=sum(t.count(-1) for t in signs.values()),
                speed_ratio_of_sums=speed,
                exact_sequences=sum(a["output_token_sha256"]==b["output_token_sha256"] for a,b in zip(base,trial)))


def assemble(kind,specs):
    paths={k:Path(v) for k,v in (p.split("=",1) for p in specs)}
    if kind=="fixed":
        rows={k:fixed(root) for k,root in paths.items()}
        assert len({v["request"] for v in rows.values()})==1
        extra={}
    else:
        trials={k:natural(src) for k,src in paths.items()}
        rows={k:a[0] for k,a in trials.items()}
        extra={f"{k}_vs_{b}":delta(d[1],a[1]) for b,d in trials.items()
               for k,a in trials.items() if b in ("w8a8","bf16","frozen") and k!=b}
    assert len({row["board"] for row in rows.values()})==1
    return dict(kind=kind,columns=METRICS,runs=rows,paired=extra)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("fixed","natural"))
    p.add_argument("output",type=Path)
    p.add_argument("specs",nargs="+")
    args=p.parse_args()
    report=assemble(args.kind,args.specs)
    print({k:v["medians"] for k,v in report["runs"].items()})
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
