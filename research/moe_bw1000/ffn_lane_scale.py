"""M166. Four signed BF16 samples and one 6+2 power/mantissa byte.

The stored FP32 step is reconstructed exactly, with two explicit fraction
bits. The integer codes use nearest rounding, ties away from zero. This is
an explicitly different transport contract, NEVER the S296 row encoder.
"""
from fractions import Fraction

MIN_E=95
END_E=158
BASE=(MIN_E-7)*4
BIAS=1.+2.**-20
GAP_DEN=2040


def header(word):
    if word==0:return 0
    if not MIN_E*128<=word<END_E*128:
        raise ValueError("normal, in-range absolute group maximum required")
    return ((word+1)>>5)+1-28-BASE


def step(code):
    if not 0<=code<=253:raise ValueError(code)
    e,m=divmod(code+BASE,4)
    return Fraction(4+m,4)*Fraction(2)**(e-127)


def check_inverse(code,raw):
    e,m=divmod(raw,1<<23)
    assert 0<e<255
    gap=Fraction((1<<23)+m)*Fraction(2)**(e-150)*step(code)-1
    assert 0<gap<Fraction(1,GAP_DEN)
    return gap


def units(a):
    """The step in units of 1/4 of the peak's BF16 significand ULP."""
    if not 128<=a<=255:raise ValueError(a)
    return 5 if a<159 else 6 if a<191 else 7 if a<223 else 8 if a<255 else 10


def prove():
    used=set()
    ratios=[]
    checked=0
    halves=0
    for e in range(MIN_E,END_E):
        for a in range(128,256):
            c=header(e*128+a-128)
            used.add(c)
            step_real=Fraction(units(a),4)*Fraction(2)**(e-134)
            assert step(c)==step_real
    assert used==set(range(1,254))
    for a in range(128,256):
        h=units(a)
        ratios.append(Fraction(4*a,h))
        for d in range(10):
            for b in range(128,(a+1 if d==0 else 256)):
                n=4*b
                den=h<<d
                q,r=divmod(n,den)
                near=q+int(2*r>=den)
                assert 0<=near<=127 and abs(2*n-2*den*near)<=den
                if 2*r==den:halves+=1
                else:assert abs(2*r-den)*GAP_DEN>=2*n
                assert (2*n*(GAP_DEN+1)+den*GAP_DEN)//(2*den*GAP_DEN)==near
                checked+=1
    assert min(ratios)==102 and max(ratios)==127
    # Smaller inputs with d>=10 cannot reach a half.
    assert 2*4*255*(GAP_DEN+1)<5*(1<<10)*GAP_DEN
    return dict(positive_headers=len(used),max_abs_code=127,min_peak_ratio=102,
                checked=checked,ties=halves,relative_l2_upper_bound=1./102.,
                condition="per quartet before route weights, normal in-range peak or all zero")


if __name__=="__main__":
    print(prove())
