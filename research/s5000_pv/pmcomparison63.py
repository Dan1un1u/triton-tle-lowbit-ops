"""Same-board memory counter comparison with matched double buffering.

MPC replays kernels. Keep launch medians as profiler observations, not
additive pieces of an uninstrumented prompt. Check the actual phase DSOs
against the tested A/B bundles before calculating relative differences.
"""
import argparse
import json
from pathlib import Path
from statistics import median


def read(root,key):
    return json.loads((root/(key+".json")).read_bytes())


def pair(history,suffix,proof):
    launched=proof["identity"]
    for mode in ("fp8","fp16"):
        assert (history["identities"][mode]["hashes"]==launched[mode]
                ==suffix["identities"][mode]["hashes"])
        assert history["identities"][mode]["digest"]==suffix["identities"][mode]["digest"]
    assert history["passes"]==8 and suffix["passes"]==4
    assert history["pci"]==suffix["pci"]
    assert history["version"]==suffix["version"]
    rows={}
    for data in (history,suffix):
        assert data["diagnostic"] and data["case"]==[47,8192,32768]
        for name,samples in data["raw"].items():
            assert len(samples)==5 and all(x.keys()==samples[0].keys() for x in samples)
            def get(metric):
                return median(x[metric] for x in samples)
            def mb(metric):
                return 1.e-6*get(metric)
            record=dict(ms=mb("gpu__time_duration.max"),read_MB=mb("ddr__read_bytes.sum"),
                        write_MB=mb("ddr__write_bytes.sum"),
                        conflicts_M=mb("mp__data_bank_conflicts_shared_mem.sum"),
                        registers=get("launch__registers_per_thread"),stack=get("launch__stack_size"),
                        mp_pct=get("mp__throughput.avg.pct_of_peak_sustained_elapsed"))
            if data is history:
                record.update(smem=get("launch__shared_mem_per_block_dynamic"),
                              ddr_pct=get("ddr__throughput.avg.pct_of_peak_sustained_elapsed"),
                              llc_pct=get("llc__sector_hit_rate.pct"))
            if name=="_prepare":
                name+=("_pass8" if data is history else "_pass4")
            assert name not in rows
            rows[name]=record
    ratios={}
    for name in ("history_q160_cached_anchor","causal_q96_pv_guard"):
        a=rows[name]
        b=rows[name+"_fp16"]
        assert a["stack"]==b["stack"]==0
        def total(x):
            return x["read_MB"]+x["write_MB"]
        ratios[name]=dict(time_ratio=a["ms"]/b["ms"],external_bytes_ratio=total(a)/total(b))
    return dict(board=history["pci"],tool=history["version"],medians=rows,ratios=ratios)


def collect(root):
    data={}
    for name,post,source in (("double","63","proof-trace44d"),("triple","44","proof-same52")):
        data[name]=pair(read(root,"pm"+post),read(root,"pmt"+post),read(root,source))
    assert data["double"]["board"]==data["triple"]["board"]
    assert data["double"]["tool"]==data["triple"]["tool"]
    # Both modes consume the same QKV fixture, and the only FP8 change
    # here is the buffering level. Check numerical signatures too.
    a=read(root,"pm63")["identities"]
    b=read(root,"pm44")["identities"]
    assert a["fp16"]["hashes"]==b["fp16"]["hashes"]
    assert a["fp8"]["hashes"][0]!=b["fp8"]["hashes"][0]
    assert a["fp8"]["hashes"][1]==b["fp8"]["hashes"][1]
    assert all(a[k]["digest"]==b[k]["digest"] for k in ("fp8","fp16"))
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--inputs",type=Path,default=Path(__file__).resolve().parent/"evidence")
    opt=p.parse_args()
    if not __debug__:
        raise RuntimeError("assertions required")
    obj=collect(opt.inputs)
    for key,v in obj.items():
        print(key,v["ratios"])
    opt.output.write_bytes((json.dumps(obj,allow_nan=False,indent=2)+"\n").encode())
