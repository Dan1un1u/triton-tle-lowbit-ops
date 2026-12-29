"""Measure the task histogram, not the contents or labels of a request."""
import torch


def burden(counts):
    assert counts.ndim==2 and counts.shape[1]==128 and not counts.is_floating_point()
    n=counts.cpu().long()
    assert int(n.min())>=0 and int(n.max())<=8192 and (n.sum(dim=1)==65536).all()
    route=n.sum().item()
    covered={}
    for label,levels in {"full":[128],"half":[64,128],"quarter":[32,128],
                         "tier":[32,64,128],"fine":[16,32,64,128]}.items():
        tail=n%128
        lower=0
        histogram={"128":int((n//128).sum())}
        for extent in levels:
            add=int(((tail>lower)&(tail<=extent)).sum())
            histogram[str(extent)]=histogram.get(str(extent),0)+add
            lower=extent
        rows=sum(int(k)*v for k,v in histogram.items())
        assert rows>=route
        covered[label]=dict(rows=rows,efficiency=route/rows,tiles=histogram)
    return dict(rows=route,sites=len(n),nonempty=int((n>0).sum()),max=int(n.max()),
                highest8_fraction=float(n.topk(8,dim=1).values.sum())/route,
                at_least_half=int(n[n>=4096].sum())/route,variants=covered)


def describe(counts):
    assert counts.shape==(192,128)
    return dict(overall=burden(counts),by_chunk=[burden(x) for x in counts.chunk(4)])
