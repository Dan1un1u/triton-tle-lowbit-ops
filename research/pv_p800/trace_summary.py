"""Sanitise single-request XProfiler timelines. Phase durations are diagnostic."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
from evidence import verify_options, validate_history, dispatch_sample, STEM, SHORT, read


def extract(base, natural=False):
    tag="natural-profile" if natural else "split-decode-route-scope-profile"
    source=base/"results"/(tag+".json")
    device=base/"profile-phases.json"
    cpu=base/"scope-phases.json"
    m=read(source)
    board=verify_options(m)
    assert len(m["samples"])==1
    row=m["samples"][0]
    assert row["projection_arm"]=="candidate"
    if natural:
        assert m["natural"] and row["qk_calls"]==192 and row["graph_replays"]==127
        assert row["shard"]==row["index"]==0
    else:
        assert row["audit"]["graph_replays"]==127
    binary=row["long_history_sha256"]["32768"]
    validate_history(row,binary)
    flags=dispatch_sample(row)
    x=read(device)
    y=read(cpu)
    assert x["hardware_track"]==y["hardware_track"]
    assert x["marks"]==131 and y["graph_replays"]==127
    assert set(x["phases"])=={"P1","P2","P3","P4","D"}
    result={}
    events={k:t for k,count,t in row["phase_event_ms"]}
    assert set(events)==set(x["phases"])
    repair_ops=("grouped_recompute","copy_repaired","merge_weighted","risk","gather_native",
                "make_mask","recompute","write_native")
    for label,group in x["phases"].items():
        short=label in ("P1","P2")
        stem=SHORT if short else STEM
        n=0 if label=="D" else (48 if short else 96)
        hits=[a for a in group["kernels"] if a["kernel"]==stem]
        assert sum(a["count"] for a in hits)==n,(label,hits)
        def timing(fn):
            records=[a for a in group["kernels"] if fn(a["kernel"])]
            return dict(n=sum(a["count"] for a in records),ms=sum(a["milliseconds"] for a in records))
        # Keep corrupt or mislabelled SDNN names in the total. Do not
        # ascribe their time to a known kernel or to a second user range.
        result[label]=dict(
            **{k:group[k] for k in ("marked_ms","busy_ms","summed_kernel_ms","launched")},
            event_ms=events[label],
            main=timing(lambda k:k==stem),read_pages=timing(lambda k:k in ("read_pages","read_kv_pages")),
            calibration=timing(lambda k:k.startswith("cohort_calibrate_")),
            repair=timing(lambda k:k in repair_ops),
            repair_kernels={name:timing(lambda k:k==name) for name in
                            repair_ops},
            packing=timing(lambda k:k=="pack_prefill_kv"),
            decode_attention=timing(lambda k:k in ("pv_one_launch","qk_reuse_query_staged","page_weights_shared","merge_encode_o")),
            ambiguous=timing(lambda k:not k.isprintable() or not k.isascii() or k=="__unresolved_range_alias__"))
    log=base/(tag+".log")
    warning=None
    if log.is_file():
        warning=log.read_bytes().count(b"fixed GHz deviates from original")
    elif (base/"clock-warnings.txt").is_file():
        warning=int((base/"clock-warnings.txt").read_text())
    return dict(board=board,binary=binary,policy=flags["policy"],graph_replays=127,
                natural=natural,clock_warnings=warning,request_s=row["wall_s"],
                targeted=flags.get("targeted",0),repair_targeted=row.get("repair_targeted"),
                merge=flags.get("merge",0),repair_merges=row.get("repair_merges"),
                request_sha=row["input_hash"] if natural else m["input_sha256"],tracks=x["traced_kernel_counts"],phases=result,scope=y["summary"],
                report_sha={p.name:sha256(p.read_bytes()).hexdigest() for p in (source,device,cpu)})


def compare(trials):
    results={str(t["policy"]):t for t in trials}
    assert len({(t["board"],t["binary"],t["request_sha"]) for t in trials})==1
    assert len(trials)==len(results)==2 and "24" in results
    assert len({(t["merge"],t.get("natural",False),t.get("targeted",0)) for t in trials})==1
    assert set(results)==({"24","29"} if trials[0]["merge"] else {"24","26"})
    for policy,r in results.items():
        print(policy,"core ms",*(round(v["main"]["ms"],4) for k,v in r["phases"].items() if k!="D"))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--natural",action="store_true",help="Use the separately instrumented shard 0 query")
    p.add_argument("trial",nargs=2,type=Path)
    args=p.parse_args()
    z=compare([extract(d,args.natural) for d in args.trial])
    args.out.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")
