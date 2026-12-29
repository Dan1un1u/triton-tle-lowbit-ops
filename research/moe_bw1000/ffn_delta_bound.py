"""Integer proof of the magnitude range needed ahead of an INT8 row scale."""
from fractions import Fraction


def units(m):
    """Unsigned finite BF16 magnitude in units of 2^-133."""
    assert 0 <= m <= 0x7f7f
    return m if m<128 else (128+(m&127))<<((m>>7)-1)


def bound(distance=1023):
    # Strictly positive margin needed. Any larger global row max and
    # any smaller input have no larger normalized magnitude.
    assert distance>0
    a,b,at=0,1,None
    for peak in range(distance,0x7f80):
        lo=127*units(peak-distance)
        hi=units(peak)
        if lo*b>a*hi:
            a,b,at=lo,hi,peak
    return Fraction(a,b),at


if __name__=="__main__":
    for d in (1022,1023,1024):
        value,word=bound(d)
        print(d,value,word,float(value))
