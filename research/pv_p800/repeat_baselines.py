"""Sensitivity to the choice of denominator over a long single-board run.

The target's measured observations are *reused* for each comparison. Only
the baseline is remeasured. Never pool fixed and naturally generated times,
and never treat two such ratios as independent trials of the target kernel.
"""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import math

from evidence import METRICS, read
from fixed_report import record, summarize as fixed_summary
from stage_results import ledger, summarize, write

OFFICIAL = ("bf16","w8a8")
FIXED = (*OFFICIAL,"frozen")


def check_fresh(old, fresh, tag, *, fixed):
    assert old["source"] != fresh["source"]
    for field in ("board","version","mode","n"):
        assert old[field] == fresh[field],(tag,field)
    if fixed:
        assert fresh["request"] == old["request"] and fresh["n"]==len(fresh["seconds"])==9
        for i,field in enumerate(METRICS):
            ts=[r[i] for r in fresh["seconds"]]
            assert all(math.isfinite(v) and v>0 for v in ts)
            assert math.isclose(median(ts), fresh["medians"][field], rel_tol=1.e-7)
        if tag=="frozen":
            for key in ("k640","early_sha","launches_per_request","early_per_request","internal_route"):
                assert old[key]==fresh[key]
    if tag in OFFICIAL:
        assert "k640" not in fresh


def compute(base, trials, tag):
    fixed=base["evidence"]
    assert tuple(trials["interim"])==OFFICIAL
    assert tag in fixed and tag not in FIXED
    candidate=fixed[tag]["formal"]
    entries={}
    used=set()
    for label in ("initial","interim","closing"):
        if label!="initial" and label not in trials:
            continue
        values=trials[label] if label!="initial" else {k:fixed[k] for k in FIXED}
        assert tuple(values)==(OFFICIAL if label=="interim" else FIXED)
        if label=="closing":
            fixed_summary(values)
        pairs={}
        for ref,item in values.items():
            current=item["formal"]
            assert current["source"] not in used
            used.add(current["source"])
            if label!="initial":
                check_fresh(fixed[ref]["formal"],current,ref,fixed=True)
                assert item["recipe"]["case"]==ref
                assert current["board"]==item["recipe"]["board"]
            assert all(candidate[k]==current[k] for k in ("board","mode","version","request"))
            pairs[ref]=dict(seconds=current["medians"],
                speedup={k:current["medians"][k]/candidate["medians"][k] for k in METRICS})
        entries[label]=pairs
    return dict(arm=tag,candidate_source=candidate["source"],measurements=entries)


def compare_natural(original, closing, arm):
    assert tuple(closing["sources"])==OFFICIAL
    assert [q["meta"] for q in original["observations"]]==[q["meta"] for q in closing["observations"]]
    assert arm not in OFFICIAL and arm in original["sources"]
    for key,src in closing["sources"].items():
        check_fresh(original["sources"][key],src,key,fixed=False)
        for field in ("board","version","mode","n"):
            assert src[field]==original["sources"][arm][field]
    # Reuse every candidate observation. Include the two initial controls
    # only as secondary arms to estimate test-retest variability.
    pack=dict(sources={**closing["sources"],arm:original["sources"][arm],
                       **{k+"_initial":original["sources"][k] for k in OFFICIAL}},
              observations=[])
    for prev,now in zip(original["observations"],closing["observations"]):
        assert set(now["measurements"])==set(OFFICIAL)
        pack["observations"].append(dict(meta=now["meta"], measurements={
            **now["measurements"],arm:prev["measurements"][arm],
            **{k+"_initial":prev["measurements"][k] for k in OFFICIAL}}))
    result=summarize(pack)
    result["agreement"]={}
    for label in OFFICIAL:
        matches={}
        for item in ("digest","correct","metric"):
            equal=sum(row["measurements"][label][item] == row["measurements"][label+"_initial"][item]
                      for row in pack["observations"])
            matches[item]=equal
        result["agreement"][label]=matches
    return result


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("result",type=Path)
    parser.add_argument("interim",type=Path,nargs=2,metavar="FIXED_DIR")
    parser.add_argument("--closing",type=Path,nargs=3,metavar="FIXED_DIR")
    parser.add_argument("--natural",type=Path,nargs=2,metavar="NATURAL_JSON")
    parser.add_argument("--tag",default="drain")
    args=parser.parse_args()
    ev=args.result.parent
    arms=dict(interim={k:record(d) for k,d in zip(OFFICIAL,args.interim)})
    if args.closing:
        arms["closing"]={k:record(d) for k,d in zip(FIXED,args.closing)}
    summary=compute(read(ev/"stage_fixed.json"),arms,args.tag)
    published=dict(fixed=arms,summary=summary)
    for name,x in summary["measurements"].items():
        print(name, [round(x["bf16"]["speedup"][k],5) for k in METRICS])
    if args.natural:
        assert args.closing
        table=ledger(zip(OFFICIAL,args.natural))
        audit=compare_natural(read(ev/"stage_ledger.json"), table,args.tag)
        published.update(natural=table,comparison=audit)
        print("natural",audit["paired"][args.tag+"_vs_bf16"]["wall_s"])
    write(args.result,published)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    main()
