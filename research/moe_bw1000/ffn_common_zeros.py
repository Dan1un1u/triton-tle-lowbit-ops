"""M203. CPU-only diagnostic of a static packing of zero coordinates.

Zero masks and expert selections never leave worker memory. The grouping is
chosen on the first eight development requests. Report aggregate coverage on
the other eight plus bounds which allow an oracle to pick the permutation.
"""
import numpy as np

WIDTH=(4,16,64)
FIELDS=("native","frequency","joint","marginal","pairs","rows","upper")


def row_pairs(x):
    """Histogram of the number of shared zero columns in unordered row pairs."""
    rows,cols=x.shape
    assert x.dtype==np.bool_ and cols<=2048
    if rows<2: return np.zeros(cols+1,dtype=np.int64)
    # Exact 0/1 dot sums are <= 2048. Do not send anything back to the GPU.
    a=x.astype(np.float32)
    counts=(a@a.T).astype(np.int32)
    diagonal=x.sum(1,dtype=np.int32)
    assert np.array_equal(counts.diagonal(),diagonal)
    hist=np.bincount(counts.reshape(-1),minlength=cols+1)-np.bincount(diagonal,minlength=cols+1)
    assert not np.any(hist%2) and hist.sum()==rows*(rows-1)
    return hist//2


def fill(caps, pairs):
    """Upper bound on the number of skippable group occurrences.

    For k covered rows a group consumes k*(k-1)/2 pair slots. At depth
    d+1 it costs another d slots. Fill cheapest levels first, allowing a
    group at each level even if no single common permutation realizes it.
    """
    total=0
    for d,cap in enumerate(caps):
        take=min(int(cap),pairs//d) if d else int(cap)
        total+=take
        pairs-=d*take
        if take<cap:break
    return total


def order(x):
    assert x.ndim==2 and x.dtype==np.bool_
    if x.size==0:return np.arange(x.shape[1]),np.arange(x.shape[1])
    freq=np.argsort(-x.sum(0),kind="stable")
    which=np.argsort(-x.sum(1),kind="stable")
    # Group identical zero patterns, putting rows with many zeros first.
    packed=np.packbits(x[which].T,axis=1,bitorder="big")
    joint=np.lexsort(packed[:,::-1].T)
    return freq,joint


def score(train,test):
    """One Gate layer or one layer and expert of Down. Count elements."""
    n,k=test.shape
    assert k==train.shape[1] and k%64==0
    if not n: return np.zeros((len(WIDTH),len(FIELDS)),dtype=np.int64)
    freq,joint=order(train)
    hist=row_pairs(test)
    z=test.sum(axis=1)
    f=test.sum(axis=0)
    levels=np.bincount(f,minlength=n+1)[:0:-1].cumsum()[::-1]
    assert levels.sum()==z.sum()
    reorders=[test,test[:,freq],test[:,joint]]
    out=[]
    for g in WIDTH:
        measured=[int(t.reshape(n,-1,g).all(-1).sum()) for t in reorders]
        pair_budget=int(hist @ (np.arange(k+1)//g))
        caps=levels//g
        marg=int(caps.sum())
        by_pairs=fill(caps,pair_budget)
        by_rows=int((z//g).sum())
        bound=min(by_pairs,by_rows)
        assert max(measured)<=bound<=by_pairs<=marg
        out.append([g*x for x in [*measured,marg,by_pairs,by_rows,bound]])
    return np.array(out,dtype=np.int64)


class Sample:
    def __init__(self):
        self.gates=[]
        self.ids=[]
        self.downs=[]

    def put(self,gate,ids,down):
        assert gate.shape==(48,127,2048) and ids.shape==(48,127,8)
        assert down.shape==(48,127,8,768)
        assert 0<=ids.min() and ids.max()<128
        self.gates.append(np.packbits(gate,axis=-1))
        self.ids.append(ids.astype(np.uint8))
        self.downs.append(np.packbits(down,axis=-1))

    def finish(self):
        assert len(self.gates)==len(self.ids)==len(self.downs)==16
        unit=np.zeros((len(WIDTH),len(FIELDS)),dtype=np.int64)
        total=dict(gate=unit.copy(),down=unit.copy())
        examined=0
        def read(src,i):
            return np.concatenate([q[i] for q in src],0)
        group=8*127
        for i in range(48):
            gate=np.unpackbits(read(self.gates,i),axis=-1).view(np.bool_)
            total["gate"]+=score(gate[:group],gate[group:])
            ids=read(self.ids,i).reshape(-1)
            down=read(self.downs,i).reshape(len(ids),-1)
            def partition(d,v):
                ix=np.argsort(d,kind="stable")
                cuts=np.bincount(d,minlength=128).cumsum()[:-1]
                return np.split(v[ix],cuts)
            half=group*8
            for fit,held in zip(partition(ids[:half],down[:half]),partition(ids[half:],down[half:])):
                if not len(held): continue
                examined+=1
                def mask(q): return np.unpackbits(q,axis=-1).view(np.bool_)
                total["down"]+=score(mask(fit),mask(held))
        return dict(width=list(WIDTH),fields=list(FIELDS),examined=examined,
                    counts={k:t.tolist() for k,t in total.items()})
