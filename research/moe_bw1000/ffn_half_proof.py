"""The stored FP16 activation peak is first scaled in FP32, as in the runner.

This is a proof about FP16-origin finite rows only. Do not apply this
multiplier to the BF16 data in the production MoE. GPU tests also compare
the old implementation for both signs including subnormal half inputs.
"""
from collections import Counter
from ffn_exact_ratio import nearest


def step(a):
    # a in [1024,2047], raw peak = a * 2**(E-10).
    # fl32(peak * fl32(1/127)) = t * 2**(E-30).
    shift=int(a>=2032)
    return nearest(a*nearest(1<<30,127),1024<<shift)<<shift


def classify(a):
    t=step(a)
    exact=(t & 0xfffff)==0
    down=(t*127-(a<<20))*(1<<18)>t
    assert exact==(a%127==0)
    # A/2 produces 63.5 before step rounding. Rounding the quotient to
    # FP32 first may change its final integer code at this one tie.
    h=nearest(a<<37,t)
    assert nearest(h,1<<18)==64-int(down)
    return "lattice" if exact else "down" if down else "up"


def certificate():
    counts=Counter(classify(a) for a in range(1024,2048))
    assert counts=={"lattice":8,"down":90,"up":926}
    # For A not divisible by 127, an exact half in [0,127] requires
    # 127 | 2*n+1, i.e. x=A/2. In all non-ties the relative margin to
    # a boundary is >=1/(2*127*2047). Steps and powers of two do not
    # overflow or underflow FP32, including the minimum half subnormal.
    res=max(abs(127*step(a)-(a<<20))*(1<<22)//(a<<20) for a in range(1024,2048))
    assert res==0
    assert (1<<19)>2*127*2047
    assert 2*127*2047*((1<<19)+1)<(1024<<9)*(1<<19)
    # On the special lattice all non-ties with d<=8 are at least
    # 1/4096 from a half, allowing rounding first to a 2**-13 grid.
    return dict(classes=dict(counts),relative_guard=1<<19,snap=1<<13,
                max_denominator=4096,all_signed_pairs=31744*31745)


def check(words,scales):
    """Check all the positive device multipliers as exact integers."""
    assert len(words)==len(scales)==31744
    worst=0.
    for ix,(w,s) in enumerate(zip(words,scales)):
        if not ix:
            assert s==0
            continue
        a=((ix&1023)|1024) if ix>=1024 else ix
        e=max(1,ix>>10)-15
        n=11-a.bit_length()
        e-=n
        a<<=n
        t=step(a)
        assert s==((e-7+127)<<23)+(t-(1<<23) if a<2032 else (t>>1))
        # factor r=(2^23+mantissa)*2^(f-150)
        den=127<<(160-e-(w>>23))
        diff=a*((1<<23)+(w&0x7fffff))-den
        kind=classify(a)
        if kind=="lattice":
            assert abs(diff)*127*(1<<14)<den
        else:
            assert (diff<0)==(kind=="down") and diff!=0
            assert (abs(diff)<<19)<den
        worst=max(worst,abs(diff)/den)
    return dict(positive=len(words)-1,worst_relative=worst)


if __name__=="__main__":
    print(certificate())
