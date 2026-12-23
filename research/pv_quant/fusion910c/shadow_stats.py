"""Separate the change in the score ABI from PV error on unchanged upstream inputs."""
from collections import defaultdict
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from campaign import SETS, parts
from quality_matrix import signature
from score import check_cfg, pointer, read, tensor_rows
from layer_plan import select, LENGTHS


def statistics(values):
    v=sorted(values)
    assert v and all(math.isfinite(x) and x>=0 for x in v)
    return dict(n=len(v), median=median(v), p99=v[math.ceil(.99*len(v))-1],
                worst=v[-1], at_or_above_1pct=sum(x>=.01 for x in v))


def result(rows):
    return {field:statistics(vals) for field,vals in rows.items()}


def campaign_tags(prefix, datasets):
    selected = list(SETS) if datasets is None else list(datasets)
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= SETS.keys():
        raise ValueError("Choose distinct campaign datasets")
    return [f"{prefix}-{ds}{i}" for ds, i, _ in parts() if ds in selected]


def compute(paths):
    keys=set()
    sources=[]
    configs=[]
    summary=defaultdict(list)
    by_arm=defaultdict(lambda:defaultdict(list))
    by_ctx=defaultdict(lambda:defaultdict(list))
    rejections=0
    changes=0
    sq_error=0.
    sq_norm=0.
    worst_row=0.
    for path in paths:
        data=read(path)
        check_cfg(data,data["physical_board"])
        assert data["retrieval_completed"] and data["pv"]["all_documents"]
        cfg=data["pv"]
        configs.append(signature(data))
        assert configs[0] == configs[-1]
        wide=configs[-1]["fp16"]
        sources.append(sha256(path.read_bytes()).hexdigest())
        for doc in data["retrieval"]:
            k=doc["input_token_sha256"]
            assert k not in keys and set(doc["order"])=={"guard","frozen"}
            keys.add(k)
            for z in tensor_rows(path.parent,doc):
                c=z["context"]
                arm=(select(cfg,"guard",z["layer"],c) if "fusion_policy" in cfg else
                     "floating" if z["layer"] in cfg["float_layers"] else "orbit")
                rejections+=z["rejects"]
                changes+=z["flag_diff"]
                sq_error+=z["sq_error"]
                sq_norm+=z["sq_norm"]
                worst_row=max(worst_row,z["max_row"])
                assert math.isclose(z["l2"]**2,z["sq_error"]/z["sq_norm"],rel_tol=.0001,abs_tol=1.e-14)
                measures=dict(matched_pv=z["l2"])
                if wide and c>16384:
                    assert z["reference_abi"]=="f16"
                    measures.update(score_only_vs_legacy=z["score_vs_legacy"],
                                    total_vs_legacy=z["all_vs_legacy"])
                for field,v in measures.items():
                    summary[field].append(v)
                    by_arm[arm][field].append(v)
                    by_ctx[c][field].append(v)
    assert len(summary["matched_pv"]) == 288*len(keys)
    assert all(len(by_ctx[c]["matched_pv"]) == 96*len(keys) for c in LENGTHS)
    return dict(sources=sources, config=configs[0], documents=len(keys),
                tensors=len(summary["matched_pv"]), pooled_matched_l2=math.sqrt(sq_error/sq_norm),
                worst_single_row=worst_row, rejected_tiles=rejections, changed_flags=changes,
                all=result(summary), by_arm={k:result(v) for k,v in by_arm.items()},
                by_context={k:result(v) for k,v in by_ctx.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    cli=argparse.ArgumentParser()
    cli.add_argument("--output",type=Path,required=True)
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--tags",nargs="+")
    group.add_argument("--prefix")
    cli.add_argument("--sets",nargs="+",choices=SETS)
    cli.add_argument("--save",type=Path,required=True)
    args=cli.parse_args()
    if args.tags and args.sets:
        cli.error("--sets requires --prefix")
    tags=args.tags or campaign_tags(args.prefix,args.sets)
    res=compute([pointer(args.output,tag) for tag in tags])
    print("SHADOW",res["documents"],res["all"])
    args.save.write_text(json.dumps(res,allow_nan=False,sort_keys=True,indent=2)+"\n")
