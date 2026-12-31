"""Separate release timings from a diagnostic wave-area estimate."""
import argparse
import json
from pathlib import Path
import statistics as st
import summary


def review(job,source):
    def read(p):return json.loads(p.read_bytes())
    x=read(job/"ffn-wave-time.json")
    plan=read(job/"ffn-plan.json")
    a=read(source/"ffn-lab.json")
    assert x["stage"]=="M247" and x["verified"] and a["verified"]
    assert all(a[k]==x[k] for k in ("bus","ref","index"))
    assert plan["study"]["source"]==x["study"] and plan["study"]["verified"]
    assert plan["overlay"]==x["contracts"] and x["ref"]==plan["ref"]["source"]
    ref=a["binaries"]["p_duet"]
    cu=x["device"]["multi_processor_count"]
    out={k:x[k] for k in ("bus","ref","index","study","stage","objects")}
    out.update(cu=cu,reference=a["study"],diagnostic=True,observations={})
    assert [v["site"]for v in x["tests"]]==[0,60,120,191]
    assert all(v["correct"]["exact"] and v["correct"]["ok"] and v["correct"]["output_l2"]<.01 for v in x["tests"])
    for key,n in dict(gate=3834,down=5112,encode=4096,post=8192,joint=8192).items():
        fields=out["objects"][key]
        base=fields["stock"]
        obs=fields["probe"]
        matches=a["norm"]["rowparity"] if key=="joint" else ref["rms" if key=="post" else key]
        assert all(base[k]==v for k,v in matches.items())
        assert base["sha256"]!=obs["sha256"] and fields["delta"]["added_sgprs"] in (6,7)
        assert not base["spills"] and all(base[k]==obs[k] for k in ("waves","lds","spills","vgprs","limit"))
        rows=[v[key] for v in x["tests"] if key in v]
        assert len(rows)==4-int(key=="joint")
        metrics=out["observations"][key]={}
        for l,c in rows[0]["limits"].items():
            original=[]
            probes=[]
            windows=[]
            for v in rows:
                assert v["limits"][l]==c and v["guard_words"]==512 and v["exact"]
                hist=summary.timing(v["launches"])
                assert v["launches"]["graph_batch"]==3 and v["launches"]["graph_replay_verified"]
                original.append(st.median(hist["normal_"+l]))
                probes.append(st.median(hist["probe_"+l]))
                assert len(v["intervals"][l])==7
                for s in v["intervals"][l]:
                    assert s["waves"]==n*base["waves"]
                    assert s["mean"]==s["integral_wave_ticks"]/(cu*s["span_ticks"])
                    assert 0<=s["same_tick"]<=s["empty_slots"]<s["waves"]
                    if key not in ("gate","down"):assert not s["empty_slots"]
                    assert s["observed_spacing"]>0
                    lo,hi=s["one_tick_range"]
                    assert lo<=s["mean"]<=hi
                    assert s["mapping"]=="hwid[15:8] and hwid[5:0]"
                    assert 0<s["mean"]<=s["max_global"]/cu<=x["device"]["max_threads_per_multi_processor"]//64
                    assert c["waves"]==s["driver_prediction"]
                    assert s["above_prediction"]==(s["max_global"]>cu*c["waves"])
                    assert s["hard_cap"]==min(x["device"]["max_threads_per_multi_processor"]//64,
                                              (x["device"]["shared_memory_per_block"]//int(l))*base["waves"])
                    if s["placement_checked"]:
                        assert s["slot_conflicts"]==0 and s["peak_per_location"]<=s["hard_cap"]
                        assert s["mask_counts"][str(s["mask_bits"])]==cu
                    windows.append(s)
            valid=all(t["placement_checked"] for t in windows)
            metrics[l]=dict(driver=c["waves"],valid=valid,stock_us=original,probe_us=probes,
                            above_prediction=sum(t["above_prediction"] for t in windows),
                            local_waves=st.median(t["local_weighted"] for t in windows) if valid else None,
                            wave_intervals=windows,median_waves=st.median(t["mean"] for t in windows),
                            probe_time_ratio=st.mean(probes)/st.mean(original))
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for k in ("job","source","output"):parser.add_argument(k,type=Path)
    args=parser.parse_args()
    result=review(args.job,args.source)
    with args.output.open("x") as f:json.dump(result,f,allow_nan=False)
