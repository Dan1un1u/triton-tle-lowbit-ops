"""Independent check of per-request and temporal sensitivity.

Consumes only the per-arm files emitted by study_protocol.py assess.
No prompt text, response or per-prompt identifier is written here.
"""
from pathlib import Path
from statistics import fmean
import argparse
import hashlib
import json
import random

TIMES=("prefill_s","decode_s","wall_s")
COUNTS={"hotpot":192,"squad":96,"lookup":96}
SEED=261229
DRAWS=20000


def checked(folder,filename,hashes):
    blob=(folder/filename).read_bytes()
    assert hashlib.sha256(blob).hexdigest()==hashes[filename]
    return json.loads(blob)


def interval(samples):
    ordered=sorted(samples)
    def p(x):
        u=(len(ordered)-1)*x
        a=int(u)
        return ordered[a]+(u-a)*(ordered[a+1]-ordered[a])
    return [p(.025),p(.975)]


def sensitivity(base,test,n=16,draws=DRAWS):
    """Paired resampling of consecutive complete windows. Same prompt order."""
    assert len(base)==len(test)==384 and 384%n==0 and n%2==0
    assert len({x["request"] for x in base})==384
    for a,b in zip(base,test,strict=True):
        assert all(a[k]==b[k] for k in ("request","index","shard","domain"))
        assert a["replay"]==b["replay"]==127 and not a["forced"] and not b["forced"]
        assert all(0<x[k]<600 for x in (a,b) for k in TIMES)
        assert a["correct"] in (0,1) and b["correct"] in (0,1)
    result=dict(block=n,blocks=384//n,draws=draws,seed=SEED,seconds={},quality={})
    size=384//n
    for key in TIMES:
        def parts(rows):
            return [fmean(x[key] for x in rows[i:i+n]) for i in range(0,384,n)]
        x,y=parts(base),parts(test)
        gap=[(a-b)*1e3 for a,b in zip(x,y)]
        rng=random.Random(SEED)
        ratio=[]
        saved=[]
        for _ in range(draws):
            ids=rng.choices(range(size),k=size)
            old=sum(x[i] for i in ids)
            new=sum(y[i] for i in ids)
            ratio.append(old/new)
            saved.append(1e3*(old-new)/size)
        result["seconds"][key]=dict(ratio=sum(x)/sum(y),saved_ms=fmean(gap),
                 ratio_block_ci95=interval(ratio),saved_block_ci95_ms=interval(saved),
                 faster_blocks=sum(v>0 for v in gap),range_ms=[min(gap),max(gap)],
                 first_half_ms=fmean(gap[:size//2]),last_half_ms=fmean(gap[size//2:]))
    for domain,count in {**COUNTS,"all":384}.items():
        pairs=[(a,b) for a,b in zip(base,test) if domain=="all" or a["domain"]==domain]
        assert len(pairs)==count
        gains=sum(b["correct"]>a["correct"] for a,b in pairs)
        losses=sum(b["correct"]<a["correct"] for a,b in pairs)
        result["quality"][domain]=dict(n=count,gains=gains,losses=losses,
            matched_outputs=sum(a["response"]==b["response"] for a,b in pairs),
            delta=(gains-losses)/count)
    return result


def read_panel(folder):
    manifest=json.loads((folder/"manifest.json").read_bytes())
    check=json.loads((folder/"aggregate.json").read_bytes())
    assert check["manifest"]==manifest
    hashes=manifest["files"]
    summary=checked(folder,"summary.json",hashes)
    assert check["summary"]==summary
    candidate,=[k for k in summary["arms"] if k.endswith("+cross")]
    def read_arm(key):
        record=checked(folder,key+".json",hashes)
        assert record["config"]["case_set"]==manifest["case_set"]
        return record["rows"]
    test=read_arm(candidate)
    out=dict(candidate=candidate,study=manifest["study"],case_set=manifest["case_set"],
             selection=check["protocol"],controls={})
    for base in ("s296","native","bf16"):
        value=sensitivity(read_arm(base),test)
        pair=summary["pairs"][candidate+"_vs_"+base]
        for key in TIMES:
            assert abs(value["seconds"][key]["ratio"]-pair["speed"][key]["ratio"])<1.e-9
        quality=value["quality"]["all"]
        assert abs(quality["delta"]-pair["tasks"]["all"]["delta"])<1.e-9
        if base=="s296":
            assert quality["matched_outputs"]==summary["same_sequences"]
        score=pair["tasks"]["all"]["ci95"]
        if base!="bf16":
            threshold=-.01 if base=="s296" else -.03
            quality.update(margin=threshold,lower_ci_clears_margin=score[0]>=threshold)
        out["controls"][base]=value
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    assert __debug__
    report=read_panel(a.folder)
    with a.output.open("x") as f:
        json.dump(report,f,allow_nan=False)
        f.write("\n")
