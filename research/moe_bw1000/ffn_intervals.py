"""M114. Aggregate diagnostics only, never use as dynamic hardware wave counters."""


def population(begin,end,pack,parts,waves,cus,cap):
    """A CTA is inside a bracket if its thread-0 clock has started but
    not ended. Normalize to the observed grid span without clock-rate assumptions.
    """
    assert len(begin)==len(end)==parts*len(pack)
    assert all(type(t)==int for t in begin+end) and min(waves,cus,cap)>0
    ok=all(v>=u>0 for u,v in zip(begin,end))
    span=max(end)-min(begin)
    if not ok or span<=0:
        return dict(valid=False,reason="zero or reversed timer")
    active=0
    useful=0
    high=0
    sums=[0]*4
    counts=[0]*4
    events=[]
    for i,(lo,hi) in enumerate(zip(begin,end,strict=True)):
        n=pack[i//parts]>>23
        assert 0<=n<=128
        tier=3 if n>64 else 2 if n>32 else 1 if n else 0
        sums[tier]+=hi-lo
        counts[tier]+=1
        if hi==lo: continue
        events.extend(((lo,1),(hi,-1)))
    last=min(begin)
    area=0
    histogram={}
    for x,delta in sorted(events):
        if x>last:
            area+=active*(x-last)
            histogram[active]=histogram.get(active,0)+x-last
        last=x
        active+=delta
        high=max(high,active)
        assert active>=0
    assert active==0 and sum(sums)==area and sum(histogram.values())==span
    useful=sum(sums[1:])
    total=area*waves/(span*cus)
    def percentile(level):
        elapsed=0
        for n,duration in sorted(histogram.items()):
            elapsed+=duration
            if elapsed>=span*level: return n*waves/cus
        raise AssertionError()
    return dict(valid=high<=cap*cus,span_ticks=span,peak_cta=high,max_allowed_cta=cap*cus,
                mean_equivalent_waves=total,work_equivalent_waves=useful*waves/(span*cus),
                mean_equivalent_fraction=total/(cap*waves),
                p10=percentile(.1),p50=percentile(.5),p90=percentile(.9),
                ctas_per_tier=counts,ticks_per_tier=sums)
