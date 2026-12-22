"""Pair the two independent boards by document and keep fresh seeds separate.

Each comparison uses the native W8A8 run from its own physical board. Aggregate
only matching attention policies. Never treat a second generation as a new row.
"""
import argparse
import json
from pathlib import Path
from statistics import fmean

from campaign import SETS
from quality_matrix import collect, tables, analyze, stratified, squad_clusters, by_source
from score import paired
from seeded import SEEDS


def same_policy(early, late):
    assert early["fp16"] == late["fp16"]
    assert early["calibration"] == late["calibration"] == "static"
    assert early["token"] is None and early["value"] is None
    assert {k:v for k,v in early.items() if k not in ("token", "value")} == {
        k:v for k,v in late.items() if k not in ("token", "value")}
    return sorted(k for k in ("token", "value") if early[k] != late[k])


def repeated(first, second, name, pilot, original="wide", cluster=None):
    aggregate = {}
    for task in first:
        a, b = first[task], second[task]
        assert set(a["native"]) == set(a[original]) == set(b["native"]) == set(b[name])
        scores = aggregate[task] = {"fused": {}, "native": {}}
        for token in a["native"]:
            if token in pilot:
                continue
            for target, prev, cur in (("fused", original, name), ("native", "native", "native")):
                x, y = a[prev][token], b[cur][token]
                assert set(x) == set(y)
                scores[target][token] = {field:(x[field]+y[field])/2 for field in x}
    report = {}
    for task, scores in aggregate.items():
        out = report[task] = {}
        inputs = sorted(scores["native"])
        for metric in scores["native"][inputs[0]]:
            x, y = [[scores[m][k][metric] for k in inputs] for m in ("native", "fused")]
            out[metric] = dict(native=fmean(x), fusion=fmean(y), comparison=paired(x,y))
        for label, prev, cur in (("fusion", original, name), ("native", "native", "native")):
            x = first[task][prev]
            y = second[task][cur]
            out[label+"_correctness_changes"] = sum(x[k]["correct"] != y[k]["correct"] for k in inputs)
    extra={}
    if cluster:
        extra["by_source"]=by_source(aggregate,[("fused","native")],cluster)
    return dict(tasks=report, differences=stratified(aggregate,"fused","native"),**extra,
                requests=sum(len(g["native"]) for g in aggregate.values()))


def external(folders, name, board, known=None, config=None):
    assert len(folders) == len(SEEDS)
    seen=set(known or set())
    merged={"native":{},name:{}}
    comparisons=[(name,"native")]
    if name=="projected":
        merged["a_table"]={}
        comparisons.extend([("a_table","native"),(name,"a_table")])
    summaries={}
    for path,seed in zip(folders, SEEDS):
        assert path.name == str(seed)
        data, modes, pilot, refs = collect(path,board,[name],["records"])
        if config is None:
            config = modes[name]
        assert not pilot and modes[name] == config
        group=data["records"]
        assert not set(group["native"]) & seen
        summaries[seed]=dict(results=tables(group,comparisons),sources=refs)
        seen.update(group["native"])
        for label in merged:
            merged[label].update(group[label])
    assert all(len(s)==216*len(SEEDS) for s in merged.values())
    return dict(board=board, new_only=tables(merged,comparisons), by_seed=summaries,
                config=config, primary_corpus_excluded=bool(known))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",required=True,type=Path,help="Primary study results")
    cli.add_argument("--primary-board",type=int,required=True)
    cli.add_argument("--other",type=Path,required=True)
    cli.add_argument("--other-board",type=int,required=True)
    cli.add_argument("--label",default="fused")
    cli.add_argument("--new",type=Path,nargs=2)
    cli.add_argument("--save",required=True,type=Path)
    args=cli.parse_args()
    assert args.primary_board != args.other_board
    label=args.label
    original = "final" if label == "retained" else "wide"
    a, c1, pilot, refs1=collect(args.output,args.primary_board,[original],list(SETS))
    b, c2, _, refs2=collect(args.other,args.other_board,[label],list(SETS))
    changes=same_policy(c1[original],c2[label])
    cluster=squad_clusters(args.output)
    assert cluster==squad_clusters(args.other)
    out=dict(primary_board=args.primary_board, second_board=args.other_board, labels=[original,label],
             changed_writer_fields=changes, primary_sources=refs1, second_sources=refs2,
             second_board_results=analyze(b,[(label,"native")]),
             repeated=repeated(a,b,label,set(),original,cluster), pilot_excluded=len(pilot))
    if pilot:
        out["without_pilot"]=repeated(a,b,label,pilot,original,cluster)
    if args.new:
        known=set().union(*(set(rows["native"]) for rows in a.values()))
        out["new_ledgers"]=external(args.new,label,args.other_board,known,c2[label])
    args.save.write_text(json.dumps(out,allow_nan=False,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    main()
