"""M255. Fixed-width communication before a full-row SwiGLU peak is known.

The message carries the local peak. The decoder is allowed the eventual
global peak as side information. It must recover the final signed W8A8
codes, not the BF16 words. No side channel, second pass over the input,
or second sender message is allowed. Uses the M222 stored-step arithmetic.
Pure Python, no hardware access.
"""
from collections import Counter
from functools import lru_cache
import json

from ffn_step_proof import LO, HI, steps, quotient, prove
from ffn_word_distance import certify

LIMIT=HI<<7
ZERO=1023
WIDTHS=(1,2,4,8,16,32,64,128)


def finite(words):
    if not words or any(type(v) is not int or not 0<=v<65536 or (v&32767)>=LIMIT for v in words):
        raise ValueError("expected unsigned raw words of finite BF16 values")


def pack(words):
    """Width-attaining construction. Not the device layout."""
    finite(words)
    n=len(words)
    if n not in WIDTHS:
        raise ValueError("unsupported width")
    idx=(n-1).bit_length()
    h=max(x&32767 for x in words)
    i=next(j for j,x in enumerate(words) if x&32767==h)
    result=(h<<(1+idx)) | (i<<1) | (words[i]>>15)
    for j,x in enumerate(words):
        if j==i:continue
        result=(result<<11) | ((x>>15)<<10) | min(h-(x&32767),ZERO)
    assert 0<=result<1<<width(n)
    return result


def width(n):
    assert n in WIDTHS
    return 15+(n-1).bit_length()+1+11*(n-1)


def unpack(x,n):
    assert type(x) is int and 0<=x<1<<width(n)
    head=x>>(11*(n-1))
    h=head>>(1+(n-1).bit_length())
    assert h<LIMIT
    i=(head>>1)&(n-1)
    result=[0]*n
    result[i]=h|((head&1)<<15)
    for j in reversed(range(n)):
        if j==i:continue
        delta=x&1023
        assert delta<=h
        result[j]=((x&1024)<<5)|(h-delta)
        x>>=11
    assert x==head
    return result


def three_words(xs):
    """Alternative, eight independent products in three unsigned 32-bit words.

    A loop-free device implementation can use fixed pairs and a priority
    maximum. No gather or shuffle of the 8 values during encoding.
    """
    finite(xs)
    if len(xs)!=8:raise ValueError("exactly eight BF16 products per message")
    key=max(((x&32767)<<3)|i for i,x in enumerate(xs))
    h,i=key>>3,key&7
    d=[min(h-(x&32767),ZERO) for x in xs]
    r=[a^d[7] for a in d]       # r[7]=0 implicitly; r[i] recovers d[7]
    s=[x>>15 for x in xs]
    a=r[0]|s[0]<<10|r[1]<<11|s[1]<<21|r[4]<<22
    b=r[2]|s[2]<<10|r[3]<<11|s[3]<<21|r[5]<<22
    c=r[6]|s[6]<<10|s[4]<<11|s[5]<<12|s[7]<<13|i<<14|h<<17
    assert a|b|c < 1<<32
    return a,b,c


def expand(packet):
    a,b,c=packet
    assert all(type(v) is int and 0<=v<2**32 for v in packet)
    h,i=c>>17,(c>>14)&7
    assert h<LIMIT
    signed=(a,a>>11,b,b>>11,(a>>22)|((c>>1)&1024),(b>>22)|((c>>2)&1024),c,(c>>3)&1024)
    base=signed[i]&1023
    result=[]
    for x in signed:
        delta=(x&1023)^base
        assert delta<=h
        result.append((h-delta)|((x&1024)<<5))
    assert max(z&32767 for z in result)==h
    return result


@lru_cache(maxsize=1)
def codes():
    # Magnitudes are positive BF16 words. m is the low 7 bits of the final
    # peak, d is the distance in BF16 word order. At d=1024 the power of
    # two exponent decreases by exactly eight and the code is always zero.
    rows=[]
    for m in range(128):
        t=steps(128+m)
        row=bytes(quotient(128+((m-d)&127),(d+127-m)//128,t) for d in range(1025))
        assert row[0]==127 and row[2]<127 and row[1023:]==bytes(2)
        assert all(u>=v for u,v in zip(row,row[1:]))
        rows.append(row)
    return tuple(rows)


def recover(words,global_peak):
    """Only the proved normal-step range and the zero row are admitted."""
    finite(words)
    if not max(x&32767 for x in words)<=global_peak<LIMIT:
        raise ValueError("bad completion")
    if global_peak==0:return (0,)*len(words)
    if global_peak<LO<<7:raise ValueError("tiny row must take the original guarded route")
    row=codes()[global_peak&127]
    return tuple((-1 if w>>15 else 1)*row[min(global_peak-(w&32767),ZERO)] for w in words)


def signatures():
    # Give each distinct adjacent response a witness on a compatible global
    # completion. Power-of-two shifts leave the steps/quotient pair invariant.
    table=codes()
    last=[max(d for d in range(ZERO+1)
              if table[(r+d)&127][d]!=table[(r+d)&127][d+1]) for r in range(128)]
    # A change for (u,u-1) with peak h is possible iff some g>=h separates
    # the two. The last such g is u+last[u mod 128]. Zero has no sign.
    counts=[1+2*sum(d<=last[(h-d)&127] for d in range(1024)) for h in range(128)]
    lo=LO<<7
    stop=(HI-8)<<7
    assert lo-1024>=128 and stop-1+1024<LIMIT
    peaks=[]
    for h in range(lo,stop):
        # The larger block has a coordinate of magnitude 127. At that
        # same coordinate every smaller selected block has magnitude <127.
        if not peaks or table[h&127][min(1024,h-peaks[-1])]<127:
            peaks.append(h)
    freq=Counter(counts[h&127] for h in peaks)
    return dict(local_word_range=[lo,stop-1],selected=len(peaks),
                signatures=dict(sorted(freq.items())),last_delta_counts=dict(sorted(Counter(last).items())))


def certificate():
    scale=prove()
    tail=certify()
    assert tail["clamp"]==ZERO
    classes=signatures()
    results={}
    for n in WIDTHS:
        # Select one representative per signature, then require that at
        # least one of the n coordinates is a signed local maximum.
        required=sum(num*(k**n-(k-2)**n) for k,num in classes["signatures"].items())
        lower=(required-1).bit_length()
        upper=width(n)
        assert lower==upper and 2**(upper-1)<required<=2**upper
        results[n]=dict(lower_bits=lower,achievable_bits=upper,
                        distinct_lower_bound=str(required),
                        bytes_per_aligned_message={b:((lower+8*b-1)//(8*b))*b for b in (1,4,8,16)})
    return dict(stage="M255",basis="integer evaluation of stored FP32 scales, no GPU timing",
                all_zero=True,global_exponent=[LO-127,HI-128],clamp=ZERO,
                half_corrections=scale["downward"],witnesses=classes,widths=results)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("assertions are required")
    print(json.dumps(certificate(),indent=2,allow_nan=False))
