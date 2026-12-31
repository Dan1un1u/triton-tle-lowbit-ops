"""Keep pinned launch objects, numeric coverage and paired times, with no tensors or paths."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path


def witness(study,compiled,run):
    def pin(f):
        return sha256(f.read_bytes()).hexdigest()
    def unpack(f):
        return json.loads(f.read_bytes())
    manifest=study/"sources.json"
    src=unpack(manifest)
    sources=["scratch_bench.py","scratch_evidence.py","stage_scratch.sh","moe_columns.py","moe_fold.py",
             "moe_reclaim.cce","moe_restore.cce","moe_expand.cce","moe_fold.cce","moe_nz.py","micro.py","micro.sh","build_vector.sh"]
    if (study/"bank_bench.py").exists():
        sources+=["bank_bench.py","decode_bench.py","decode_trace.sh"]
    narrow=(compiled/"base/w256").is_dir()
    if narrow:
        sources+=["narrow_bench.py","stage_narrow.sh","make_columns.py","build_columns.sh","layout_bench.py"]
    used={f:pin(study/f) for f in sources}
    if not used.items()<=src["files"].items():
        raise ValueError("source drift")
    base=compiled/"base"
    spec=unpack(base/"index.json")
    for key,digest in spec["files"].items():
        if pin(base/key)!=digest:
            raise ValueError(key)
    vector={p.stem:pin(p) for p in compiled.glob("*.o")}
    if not narrow and pin(compiled/"new/moe_reclaim.o")!=vector.get("moe_reclaim"):
        raise ValueError("restore build")
    binary=spec["files"]["w512/scaled.o"]
    records=[]
    for i in (0,1):
        r=unpack(run/f"micro{i}.json")
        if (r["rank"]!=i or not r["records"] or pin(run/f"rank{i}-{binary}.npubin")!=binary):
            raise ValueError("rank or object")
        if narrow:
            tail=spec["files"]["w256/scaled.o"]
            if pin(run/f"rank{i}-{tail}.npubin")!=tail:
                raise ValueError("unverified W256 launcher")
        for row in r["records"]:
            row["samples"]=[[s[k] for k in ("step","name","inner","ms")] for s in row["samples"]]
        records.append(r)
    return dict(commit=src["commit"],bundle=pin(manifest),inputs=used,
                builds=dict(columns=spec,vector=vector),workers=records)


if __name__=="__main__":
    cli=ArgumentParser(description=__doc__)
    for key in ("study","compiled","run"):
        cli.add_argument(key,type=Path)
    print(json.dumps(witness(**vars(cli.parse_args())),separators=(",",":"),allow_nan=False))
