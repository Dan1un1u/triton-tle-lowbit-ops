"""M238. A fixed-width message that preserves S296 codes, not BF16 values.

For a nonnegative finite BF16 word h, its value in units of 2**-133 is
an integer v(h). If h is a local maximum and H a row maximum, clipping
the magnitude distance to 1023 cannot move a discarded value across
the first S296 code boundary. The result only concerns the projection
whose next operation is full-row dynamic quantization.
"""
from fractions import Fraction

from ffn_step_proof import MARGIN


def value(u):
    assert 0<=u<0x7f80
    if u<128:return u
    return (128+(u&127))<<((u>>7)-1)


def certify():
    maxratio=Fraction(0)
    for h in range(1,0x7f80):
        a=value(h)
        assert a>value(h-1)
        if h>=1023:
            maxratio=max(maxratio,Fraction(value(h-1023),a))
    assert maxratio==Fraction(129,32768)
    # M222 validates the device multiplier in the normal input domain.
    # The clipped AND the original magnitude round to zero even with
    # the largest allowed upward multiplier perturbation.
    upper=127*maxratio*Fraction(MARGIN+1,MARGIN)
    assert upper<Fraction(1,2)
    # Tight for this BF16 word-distance rule. 1022 can instead encode 1.
    h=127<<7
    q=Fraction(127*value(h-1022),value(h))
    assert q*Fraction(MARGIN-1,MARGIN)>Fraction(1,2)
    return dict(finite_magnitudes=0x7f80,clamp=1023,
                max_ratio=[maxratio.numerator,maxratio.denominator],
                perturbed_upper=float(upper),one_step_earlier=float(q),
                bits_per_group=192,group_size=16)


def send(words):
    assert len(words)==16 and all(0<=v<=65535 and (v&32767)<0x7f80 for v in words)
    h=max(w&32767 for w in words)
    c=[min(h-(w&32767),1023)|((w>>15)<<10) for w in words]
    head=(h<<16)|(c[15]<<5)
    b=[]
    for k in range(5):
        x,y,z=c[3*k:3*k+3]
        b.append(x|(y<<11)|((z&1023)<<22))
        head|=(z>>10)<<k
    return [head]+b


def receive(buf):
    assert len(buf)==6 and all(0<=w<2**32 for w in buf)
    head,*b=buf
    h=head>>16
    assert h<0x7f80
    c=[]
    for k,t in enumerate(b):
        c.extend([t&2047,(t>>11)&2047,(t>>22)|(((head>>k)&1)<<10)])
    c.append((head>>5)&2047)
    assert min(w&1023 for w in c)==0 and all((w&1023)<=h for w in c)
    return [(h-(w&1023))|((w&1024)<<5) for w in c]
