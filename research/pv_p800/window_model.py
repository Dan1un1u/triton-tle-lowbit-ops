"""Can a count of INT8 panels alone predict graph time?

For each total context independently, infer the savings from scalar panel
counts and then add two low-cost descriptors of the dispatch. Neither fit
uses measured data for the real policy. Hold out all layers numbered l mod 4
while predicting that fold. The diagnostic maximum coverage is not a valid
approximation to the target model.
"""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from evidence import read
from stage_results import write


def design(v):
    assert len(v)==4 and all(int(n)==n>=0 for n in v)
    return [sum(v),sum(n>0 for n in v),max(v)-min(v)]


def predict(records):
    assert len(records)==48 and [r["index"]%48 for r in records]==list(range(48))
    rows=[]
    for j,r in enumerate(records):
        n=sum(r["panels"]["127"])
        assert n==sum(r["panels"]["balanced"])==sum(r["panels"]["concentrated"])
        rows.append(dict(index=r["index"],panels=n,design=design(r["panels"]["127"]),
                         observed_us=1000*(r["ms"]["zero"]-r["ms"]["127"])))
    training=("all","balanced","concentrated")
    for test in range(4):
        other=[r for j,r in enumerate(records) if j%4!=test]
        design_rows=[(r,k) for r in other for k in training]
        x=np.asarray([design(r["panels"][k]) for r,k in design_rows])
        y=np.asarray([(r["ms"]["zero"]-r["ms"][k])*1000 for r,k in design_rows])
        assert len(x)==len(y)==108 and np.linalg.matrix_rank(x)==3
        for key,n in (("count",1),("joint",3)):
            # A zero-length window entails the identical binary and no transitions.
            coeff=np.linalg.lstsq(x[:,:n],y,rcond=None)[0]
            for r in rows[test::4]:
                r[key+"_us"]=float(np.dot(r["design"][:n],coeff))
        slope=sum((r["ms"]["zero"]-r["ms"]["all"])*1000 for r in other)/sum(
            sum(r["panels"]["all"]) for r in other)
        for r in rows[test::4]:
            r["max_slope_us"]=slope*r["panels"]
    return rows


def aggregate(source):
    assert [x["index"] for x in source]==list(range(96,192))
    rows=predict(source[:48])+predict(source[48:])

    def sample(first,last):
        items=source[first:last]
        values=rows[first:last]
        assert [v["index"] for v in values]==[s["index"] for s in items]
        observed=[r["observed_us"] for r in values]
        mixed=[r for r in values if r["panels"]>0]
        matched=[s for s in items if s["panels"]["balanced"]!=s["panels"]["concentrated"]]
        assert all(sum(s["panels"]["balanced"])==sum(s["panels"]["concentrated"]) for s in matched)
        # Fixed 96 layer-context observations. No claim about a population of models.
        saving=np.array([1000*(r["ms"]["concentrated"]-r["ms"]["balanced"]) for r in matched])
        equal=[s for s in items if s["panels"]["balanced"]==s["panels"]["concentrated"]]
        assert equal and mixed
        null=[1000*abs(s["ms"]["balanced"]-s["ms"]["concentrated"]) for s in equal]
        medians={}
        for field in ("max_slope","count","joint"):
            err=np.array([r[field+"_us"]-r["observed_us"] for r in mixed])
            medians[field]=dict(sum_ms=sum(r[field+"_us"] for r in values)/1000.,
                                mae_us=float(np.abs(err).mean()),
                                median_abs_us=float(np.median(np.abs(err))),
                                max_abs_us=float(np.abs(err).max()))
        return dict(predictions=medians,observed_ms=sum(observed)/1000.,active=len(mixed),
                    opportunities=len(saving),balanced_faster=int((saving>0).sum()),
                    difference_ms=float(saving.sum()/1000.),
                    median_us=float(np.median(saving)),
                    median_abs_us=float(np.median(abs(saving))),
                    control_pairs=len(null),control_median_abs_us=float(np.median(null)),
                    opposite_sign=sum(r["observed_us"]<=0 for r in mixed))
    return dict(folds=4,points=rows,summary={ctx:sample(lo,hi) for ctx,lo,hi in
        (("24576",0,48),("32768",48,96),("all",0,96))})


if __name__=="__main__":
    a=ArgumentParser(description=__doc__)
    a.add_argument("input",type=Path)
    a.add_argument("output",type=Path)
    args=a.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    sample=read(args.input)
    result=aggregate(sample["records"])
    result["source"]=sample["source"]
    write(args.output,result)
    for key,x in result["summary"].items():
        print(key,x["opportunities"],x["balanced_faster"],x["difference_ms"])
    print(result["summary"]["all"])
