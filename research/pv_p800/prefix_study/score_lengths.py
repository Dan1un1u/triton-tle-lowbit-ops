"""Check each independent prompt, not a sum of phases from a 32K request."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
from statistics import median
import struct
from length_driver import CONTEXTS,C,METRICS,STEM,schedule

FORCED="cf938f7a6e21ea9b54173c7f8e14f031d94f983f5c931e7dd4364ec466bc045e"


IO_MODES={"prefix-live-io":7,"prefix-live-local":6}


def move_counts(tag,blocks):
    assert tag in IO_MODES and 1<=blocks<=4
    count=48*min(2,blocks)
    return [count if IO_MODES[tag]&1 else 0,count,48*blocks]


def inputs():
    rng=Random(20261129)
    ids=[rng.randrange(1024,16384) for _ in range(4*C)]
    return {str(n):sha256(struct.pack(f"<{n}I",*ids[:n])).hexdigest() for n in CONTEXTS}


def valid_run(doc,tag,original):
    v=original["formal"]
    assert doc["done"] and doc["mode"]==v["mode"]=="FULL_DECODE_ONLY"
    assert doc["version"]==v["version"] and doc["board"]==v["board"]
    assert doc["checkpoints"]==inputs() and doc["repeats"]==9
    assert doc["settings"]==dict(max_num_batched_tokens=8192,max_num_seqs=1,block_size=128,
            enable_prefix_caching=False,max_model_len=32896,num_gpu_blocks_override=260,
            tensor_parallel_size=1,dtype="bfloat16",async_scheduling=False,enforce_eager=False,
            enable_chunked_prefill=True)
    custom=tag not in ("bf16","w8a8")
    if custom:
        assert doc["arm"]=="portable"
        assert doc.get("live_decode")==v.get("live_decode")
        assert doc.get("decode_native_counts")==v.get("decode_native_counts")
        assert doc["k640"]==v["k640"] and doc["short"]==v["early_sha"]
    else:
        assert doc["arm"]==tag and doc["weight"]==("torch.int8" if tag=="w8a8" else "torch.bfloat16")
    def check(rows,planned):
        assert len(rows)==len(planned)*(1+int(custom))
        p=0
        for i,n in planned:
            arms=("official",) if not custom else (("candidate","stock") if i%2 else ("stock","candidate"))
            for arm in arms:
                a=rows[p]
                p+=1
                m=n//C
                assert a["index"]==i and a["ctx"]==n and a["route"]==arm
                assert a["graphs"]==127 and a["request_ticks"]==m+127 and a["forced"]==128
                assert a["output_hash"]==FORCED and len(a["events_ms"])==m+1
                assert all(math.isfinite(t) and t>0 for t in a["events_ms"]+[a[k] for k in METRICS])
                assert a["wall_s"]>=a["prefill_s"]+a["decode_s"]
                if custom:
                    if tag in IO_MODES:
                        assert v["prefix_io"]==move_counts(tag,4) and len(v["prefix_io_sha256"])==9
                        assert a["input_moves"]==move_counts(tag,m)
                    else:
                        assert "input_moves" not in a
                    assert a["policy"]==v["pv_dispatch"]["policy"]
                    assert a["int8_qk"]==48*m and a["bounded"]==(48*m if arm=="candidate" else 0)
                    assert a["early"]=={str(t):48 for t in CONTEXTS[:2] if t<=n}
                    if "sampler_sha" in v:
                        assert a["direct_sample"]==a["early"]
                    late=[str(t) for t in CONTEXTS[2:] if t<=n]
                    assert a["calls"]==dict.fromkeys(late,96)
                    assert a["history"]==dict.fromkeys(late,STEM)
                    assert a["binaries"]==dict.fromkeys(late,doc["k640"])
                    assert a["projection"]==dict.fromkeys(("qkv","o","qscale"),48*m)
                    assert len(a["repairs"])==m and all(0<=count<=48 for count in a["repairs"])
    check(doc["warmups"],[(-1,n) for n in CONTEXTS])
    check(doc["rows"],list(schedule(9)))
    for n in CONTEXTS:
        rows=[a for a in doc["rows"] if a["ctx"]==n and a["route"]!="stock"]
        assert len(rows)==9
        assert doc["medians"][str(n)]=={k:median(x[k] for x in rows) for k in METRICS}


def compare(arms,original):
    assert {"bf16","w8a8","early-flags"}<=set(arms)
    ref=arms["bf16"]
    out={}
    for tag,data in arms.items():
        valid_run(data,tag,original[tag])
        assert data["board"]==ref["board"]
        out[tag]={}
        for n in CONTEXTS:
            timing=data["medians"][str(n)]
            out[tag][str(n)]=dict(seconds=timing)
            for base in ("bf16","w8a8","early-flags"):
                base_t=arms[base]["medians"][str(n)]
                out[tag][str(n)]["vs_"+base]={k:base_t[k]/timing[k] for k in METRICS}
    return out


def controls(directory,arms):
    """Resolve all reference records from this run on the participant's own card."""
    out={}
    for name in arms:
        assert Path(name).name==name and name not in (".","..","")
        scope=directory/name
        provenance=json.loads((scope/"case.json").read_bytes())
        assert provenance["case"]==name
        run=json.loads((scope/"fixed.json").read_bytes())
        v=run["formal"]
        assert v["board"]==provenance["board"] and v["n"]==9
        if name.startswith("prefix-"):
            assert len(v["sampler_sha"])==64
        out[name]=run
    return out


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("out",type=Path)
    a.add_argument("runs",nargs="+")
    a.add_argument("--candidate",action="append",default=[],help="case=path/to/fixed.json")
    a.add_argument("--run-dir",type=Path,help="use this run's <directory>/<case>/{case,fixed}.json for each arm")
    opt=a.parse_args()
    assert __debug__
    control=Path(__file__).resolve().parent.parent/"evidence/stage_fixed.json"
    assert opt.run_dir is None or not opt.candidate
    h=json.loads(control.read_bytes())["evidence"] if opt.run_dir is None else {}
    for item in opt.candidate:
        name,path=item.split("=",1)
        assert name not in h
        h[name]=json.loads(Path(path).read_bytes())
        assert len(h[name]["formal"]["sampler_sha"])==64
    raw={}
    for item in opt.runs:
        name,file=item.split("=",1)
        assert name not in raw
        raw[name]=json.loads(Path(file).read_bytes())
    if opt.run_dir is not None:
        h=controls(opt.run_dir,raw)
    report=compare(raw,h)
    for tag,series in report.items():
        for n,line in series.items():
            print(tag,n,[round(line["seconds"][k],5) for k in METRICS],
                    [round(line["vs_bf16"][k],4) for k in METRICS])
    opt.out.write_bytes((json.dumps(dict(raw=raw,report=report),separators=(",",":"),allow_nan=False)+"\n").encode())
