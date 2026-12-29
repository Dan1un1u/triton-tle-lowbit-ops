"""M163. Exact integer reference for symmetric BF16 peak quantization.

If Y and A>0 are finite normal BF16 numbers and |Y|<=A then
127 |Y|/A = 127 b / (a 2^d), 128<=a,b<=255, d>=0. Non-ties
have relative distance at least 1/(254*255) to the nearest half.
For a!=254 the only possible half is 63.5 (round up to even).
For a==254 the multiplier is a power of two. This permits a slight
positive multiplier bias in the first case and an exact shift in
the second. No assertion about untested hardware reciprocal accuracy.
"""
from fractions import Fraction
from collections import Counter

MARGIN=254*255
BIAS_NUM=127*4096+1
BIAS=BIAS_NUM/4096
MIN_E=95
MAX_E=159


def nearest(num,den):
    assert 0<=num and den>0
    i,j=divmod(num,den)
    return i+int(2*j>den or (2*j==den and i%2==1))


def words(a):
    for d in range(9):
        for b in range(128,a+1 if d==0 else 256):
            yield b,d


def prove():
    ties=Counter()
    smallest=Fraction(1)
    witness=[]
    total=0
    for a in range(128,256):
        for b,d in words(a):
            n=127*b
            div=a<<d
            i,j=divmod(n,div)
            gold=nearest(n,div)
            gap=abs(2*j-div)
            total+=1
            if gap==0:
                ties["power" if a==254 else "other"]+=1
                assert a==254 or (i==63 and gold==64 and d==1 and b==a)
            else:
                assert MARGIN*gap>=2*n
                if gap*smallest.denominator<smallest.numerator*2*n:
                    smallest=Fraction(gap,2*n)
                    witness=[a,b,d]
            if a==254:
                assert nearest(b,2<<d)==gold
            else:
                # All real multipliers between these two endpoints work.
                assert nearest(n*(1<<20)+n,div*(1<<20))==gold
                assert nearest(n*(1<<17)+n,div*(1<<17))==gold
    # d>=9 never reaches 0.5 even with positive relative bias.
    assert 2*127*255*(MARGIN+1)<128*(1<<9)*MARGIN
    return dict(checked=total,normal_peak_significands=128,half=dict(ties),
                proven_relative_denominator=MARGIN,smallest_gap=[smallest.numerator,smallest.denominator],
                witness=witness,first_zero_distance=9,bias=BIAS)


def check_multiplier(word,raw):
    """Check a device multiplier using integers, no host floating error."""
    e,a=word//128,128+word%128
    assert MIN_E<=e<MAX_E and 0<raw<0x7f800000
    f,m=raw>>23,0x800000+(raw&0x7fffff)
    assert 0<f<255
    # (a*2^(e-134)) * (m*2^(f-150)) / 127.
    error=Fraction(a*m,127)*Fraction(2)**(e+f-284)-1
    if a==254: assert error==0,(word,raw)
    else: assert 0<error<Fraction(1,MARGIN),(word,raw)
    return error


if __name__=="__main__":
    print(prove())
