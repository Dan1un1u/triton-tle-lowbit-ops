"""M222. RNE after the S296 stored FP32 step, not ideal 127*x/peak.

All reference values here use integer arithmetic. For peak=a*2**(E-7),
the stored step is t*2**(E-30). The special test for 63.5 decides whether
the FP32 division lies strictly below the lower rounding midpoint.
"""
from fractions import Fraction

from ffn_exact_ratio import MARGIN, nearest, words

# BF16 unbiased peak exponents [-118,127]. All relevant numerators and
# the stored step are normal FP32 here. Tiny/exceptional rows are separate.
LO, HI = 9, 255


def steps(a):
    assert 128 <= a <= 255
    reciprocal = nearest(1 << 30, 127)
    wide = int(a >= 254)
    sig = nearest(a * reciprocal, 128 << wide)
    assert 1 << 23 <= sig < 1 << 24
    return sig << wide


def quotient(b, d, t):
    n, den = b << 23, t << d
    e = n.bit_length() - den.bit_length()
    if (n << max(0,-e)) < (den << max(0,e)):
        e -= 1
    shift = 23 - e
    return nearest(nearest(n << shift, den), 1 << shift)


def downward(a):
    t = steps(a)
    # (peak/2)/step < 63.5 - 2^-19, strictly, since the tie rounds
    # to the even FP32 number 63.5.
    return (127 * t - (a << 23)) << 18 > t


def correction_bits(step_word):
    residual = ((127 * step_word + 128) & 255) - 128
    threshold = 32 + ((step_word >> 18) & 31)
    if not (step_word & 0x7fffff):
        return 0
    return -16 if residual > threshold else 16


def prove():
    total, changed = 0, []
    margins = []
    for a in range(128,256):
        t = steps(a)
        sig = t >> int(a >= 254)
        err = 127*t - (a << 23)
        margins.append(err)
        bias = correction_bits(sig)
        assert (bias == 0) == (a == 254)
        assert (bias < 0) == downward(a)
        assert abs(err)*MARGIN < a << 23
        for b,d in words(a):
            q = nearest(127*b, a << d)
            r = quotient(b,d,t)
            if q != r:
                assert q == 64 and r == 63 and downward(a) and b == a and d == 1
                changed.append(a)
            total += 1
    assert changed == [a for a in range(128,256) if downward(a)]
    assert len(changed) == 10 and 254 not in changed
    return dict(downward=changed, table_pairs=total, residual=[min(margins),max(margins)])


def check(word, actual_step, factor):
    e, a = word >> 7, 128 + (word & 127)
    assert LO <= e < HI
    t = steps(a)
    wide = int(a >= 254)
    exact = ((e - 7 + wide) << 23) | ((t >> wide) & 0x7fffff)
    assert actual_step == exact
    f, m = factor >> 23, (factor & 0x7fffff) | (1 << 23)
    assert 0 < f < 255
    error = Fraction(a*m,127) * Fraction(2)**(e+f-284) - 1
    if a == 254:
        assert error == 0
    else:
        assert (error < 0) == downward(a) and 0 < abs(error) < Fraction(1,MARGIN)
    return error


if __name__ == "__main__":
    print(prove())
