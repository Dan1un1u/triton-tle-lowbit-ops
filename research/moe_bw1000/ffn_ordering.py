"""CPU description for load-balance probes. No runtime dependence on expert counts."""
def spread(large,small):
    """Stable balanced merge. Ceiling is expressed with integer arithmetic."""
    t=len(large)+len(small)
    out=[0]*t
    for i,v in enumerate(small):
        out[i*t//len(small)]=v
    for i,v in enumerate(large):
        out[((i+1)*t-1)//len(large)]=v
    return out


def variants(counts):
    assert len(counts)==128 and sum(counts)==65536 and min(counts)>=0
    items=[]
    start=0
    for e,length in enumerate(counts):
        for i in range(0,length,128):
            live=min(128,length-i)
            desc=start+i+(e<<16)+(live<<23)
            assert 0<desc<2**31
            items.append(desc)
        start+=length
    def n(x): return x>>23
    def eid(x): return x>>16&127
    short=[w for w in items if n(w)<=64]
    long=[w for w in items if n(w)>64]
    cold=[w for w in items if counts[eid(w)]<=128]
    warm=[w for w in items if counts[eid(w)]>128]
    def ordinal(w):
        e=eid(w)
        return ((w&65535)-sum(counts[:e]))//128
    # Deliberate cache-unfriendly control. Consecutive tiles change expert.
    stride=sorted(items,key=ordinal)
    choices=dict(
        original=items,reverse=items[::-1],cold_first=cold+warm,
        cold_last=warm+cold,spread=spread(warm,cold),short=spread(long,short),
        stripe=stride)
    assert 0<len(items)<=639
    for k,w in choices.items():
        assert sorted(w)==sorted(items)
    def profile(w):
        def distinct(group): return len({eid(x) for x in group})
        windows={str(width):[distinct(w[s:s+width]) for s in range(0,len(w),width)]
                 for width in (8,32)}
        return dict(mean_experts={k:sum(g)/len(g) for k,g in windows.items()},
                    changes=sum(eid(a)!=eid(b) for a,b in zip(w,w[1:])))
    data=dict(tiles=len(items),short=len(short),cold=len(cold),
              schedules={k:profile(w) for k,w in choices.items()})
    return {k:w+[0]*(639-len(w)) for k,w in choices.items()},data
