"""Sanitise single-request XProfiler timelines. Phase durations are diagnostic."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
from evidence import verify_options, validate_history, dispatch_sample, STEM, SHORT, read


def extract(base):
    tag="split-decode-route-scope-profile"
    source=base/"results"/(tag+".json")
    device=base/"profile-phases.json"
    cpu=base/"scope-phases.json"
    m=read(source)
    board=verify_options(m)
    assert len(m["samples"])==1
    row=m["samples"][0]
    assert row["projection_arm"]=="candidate"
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
            main=timing(lambda k:k==stem),read_pages=timing(lambda k:k in ("read_pages","read_kv_pages")),
            calibration=timing(lambda k:k.startswith("cohort_calibrate_")),
            repair=timing(lambda k:k in ("grouped_recompute","copy_repaired","merge_weighted")),
            repair_kernels={name:timing(lambda k:k==name) for name in
                            ("grouped_recompute","copy_repaired","merge_weighted")},
            packing=timing(lambda k:k=="pack_prefill_kv"),
            decode_attention=timing(lambda k:k in ("pv_one_launch","qk_reuse_query_staged","page_weights_shared","merge_encode_o")),
            ambiguous=timing(lambda k:not k.isprintable() or not k.isascii() or k=="__unresolved_range_alias__"))
    return dict(board=board,binary=binary,policy=flags["policy"],graph_replays=127,
                merge=flags.get("merge",0),repair_merges=row.get("repair_merges"),
                request_sha=m["input_sha256"],tracks=x["traced_kernel_counts"],phases=result,scope=y["summary"],
                report_sha={p.name:sha256(p.read_bytes()).hexdigest() for p in (source,device,cpu)})


def compare(trials):
    results={str(t["policy"]):t for t in trials}
    assert len({(t["board"],t["binary"],t["request_sha"]) for t in trials})==1
    assert len(trials)==len(results)==2 and "24" in results
    assert len({t["merge"] for t in trials})==1
    assert set(results)==({"24","29"} if trials[0]["merge"] else {"24","26"})
    for policy,r in results.items():
        print(policy,"core ms",*(round(v["main"]["ms"],4) for k,v in r["phases"].items() if k!="D"))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("trial",nargs=2,type=Path)
    args=p.parse_args()
    z=compare([extract(d) for d in args.trial])
    args.out.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n")
