"""Compare fixed V tables by actually installed scale digests and matched requests."""
import argparse
import json
from pathlib import Path

from campaign import SETS, parts
from quality_matrix import collect, signature, by_source, squad_clusters, analyze
from replication import external
import scale_pair
from score import read, pointer, check_cfg
from seeded import SEEDS
from tables import VALUE, KEY


def audit(folder, board, default, standalone, extra):
    label="projected"
    group,cfg,pilot,refs=collect(folder,board,[label],list(SETS))
    seen=set().union(*(set(q["native"]) for q in group.values()))
    base=read(default)
    replacement=read(standalone)
    for raw in (base,replacement):
        check_cfg(raw,board)
        assert raw["completed"] and len(raw["samples"])==24 and len(raw["free_output"])==6
    assert base["pv"]["fixed_kv"]["scales"]==[KEY,VALUE]
    assert replacement["pv"]["fixed_kv"]["scales"]==[KEY,scale_pair.PROJECTED]
    assert dict(signature(base),scales=[KEY,scale_pair.PROJECTED])==signature(replacement)==cfg[label]
    assert base["config"]["model_config_sha256"]==replacement["config"]["model_config_sha256"]
    ids=dict(initial=[w["tables"] for w in replacement["kv_install"]],
             control=[w["tables"] for w in base["kv_install"]])
    for path in [folder,*[extra/str(seed) for seed in SEEDS]]:
        for task,i,_ in parts():
            if path!=folder and task!="records":
                continue
            case=read(pointer(path,f"{label}-{task}{i}"))
            assert scale_pair.proof(case)==ids
            assert case["config"]["model_config_sha256"]==base["config"]["model_config_sha256"]
    compare=[(label,"native"),("a_table","native"),(label,"a_table")]
    study=analyze(group,compare)
    study.update(board=board,sources=refs,configs=cfg,table_ids=ids)
    clusters=squad_clusters(folder)
    study["by_source"]=by_source(group,compare,clusters)
    if pilot:
        cut={ds:{m:{k:s for k,s in answers.items() if k not in pilot} for m,answers in rows.items()}
             for ds,rows in group.items()}
        assert all(len(group[ds]["native"])-len(cut[ds]["native"])==16 for ds in group)
        study["without_pilot"]=analyze(cut,compare)
    study["new_ledgers"]=external([extra/str(seed) for seed in SEEDS],label,board,seen,cfg[label])
    return study


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--board",required=True,type=int)
    parser.add_argument("--default",required=True,type=Path,help="Timing report with A scales")
    parser.add_argument("--standalone",required=True,type=Path,help="Timing report with new static V")
    parser.add_argument("--save",required=True,type=Path)
    parser.add_argument("--extra",type=Path,help="If unset, read new seed folders inside --output")
    args=parser.parse_args()
    report=audit(args.output,args.board,args.default,args.standalone,args.extra or args.output)
    args.save.write_text(json.dumps(report,sort_keys=True,allow_nan=False,indent=2)+"\n")
