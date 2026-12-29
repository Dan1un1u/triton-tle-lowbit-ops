"""M93. Upper bounds on installing a row scale after a fixed subset of channels."""
from pathlib import Path
import argparse
import json

import torch

WIDTHS=(16,32,64,128,256,384)
TILES=(16,32,64,128)


def observe(d):
    code=d["mid"]
    assert code.shape==(65536,768) and code.dtype==torch.int8
    assert code.min()>-128 and (code.abs().amax(1)==127).all()
    masks=code.abs()==127
    record=dict(site=int(d["call"]),rows=len(masks),channels=768,
                q_nonzero=float(torch.count_nonzero(code))/code.numel(),
                peak_multiplicity=float(masks.sum())/len(masks),widths={})
    # Every true absolute peak has |code|=127. The converse need not hold.
    for w in WIDTHS:
        record["widths"][w]=dict(count_bound=0,alternate_hits=0,alternate_rows=0,
                                groups={t:dict(full=0,rows=0) for t in TILES})
    start=0
    for n in d["counts"].tolist():
        if not n: continue
        hit=masks[start:start+n]
        start+=n
        total=hit.sum(0).sort(descending=True).values.cumsum(0)
        first=hit[0::2].sum(0).argsort(descending=True,stable=True)
        # Test on odd rows within the expert. Also evaluate tiles on ALL rows
        # with an optimistic in-sample ranking. Do not use this as a lower bound.
        oracle=hit.sum(0).argsort(descending=True,stable=True)
        alt=hit[1::2].index_select(1,first[:max(WIDTHS)]).byte().argmax(1)
        any_at_max=hit[1::2].index_select(1,first[:max(WIDTHS)]).any(1)
        alt=torch.where(any_at_max,alt,768)
        known=hit.index_select(1,oracle[:max(WIDTHS)])
        pos=torch.where(known.any(1),known.byte().argmax(1),768)
        for w in WIDTHS:
            r=record["widths"][w]
            r["count_bound"]+=min(n,int(total[w-1]))
            r["alternate_hits"]+=int((alt<w).sum())
            r["alternate_rows"]+=len(alt)
            for t in TILES:
                # Count rows requiring no fallback. Include partially filled tiles.
                pad=(-n)%t
                last=torch.nn.functional.pad(pos,(0,pad),value=-1).view(-1,t).amax(1)
                full=t*int((last<w).sum())-pad*int(last[-1]<w)
                r["groups"][t]["full"]+=full
                r["groups"][t]["rows"]+=n
    assert start==len(code)
    for r in record["widths"].values():
        r["count_bound"]/=len(code)
        r["odd_coverage"]=r["alternate_hits"]/r["alternate_rows"]
        for g in r["groups"].values():
            g["in_sample_row_fraction"]=g["full"]/g["rows"]
    return record


def run(cases,output):
    stats=[]
    for f in sorted(cases.glob("block*pt")):
        r=observe(torch.load(f,map_location="cpu",weights_only=True))
        stats.append(r)
        print(r["site"],[(w,round(v["count_bound"],4),round(v["odd_coverage"],4),
                          round(v["groups"][64]["in_sample_row_fraction"],4))
                         for w,v in r["widths"].items()])
    assert sorted(t["site"] for t in stats)==[0,60,120,191]
    result=dict(diagnostic=True,measures="coverage of rounded abs(code)==127",
                count_bound="best-per-expert sum of channel counts capped by rows",
                odd_coverage="trained on even rows, measured on odd, within expert",
                groups="in-sample frequency ranking, whole tiles weighted by valid rows",
                tests=stats)
    with output.open("x",encoding="utf-8") as dst:
        json.dump(result,dst,ensure_ascii=False,indent=1,allow_nan=False)
        dst.write("\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cases",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    run(args.cases,args.out)
