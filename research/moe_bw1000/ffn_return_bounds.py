"""Prove M160's exponent shortcut by integer enumeration for normal BF16."""


def exponent(word):
    if not 0<=word<0x7f80: raise ValueError("absolute, finite BF16 word required")
    if not word:return 127
    return min(253,max(1,((word+1)>>7)-6))


def verify():
    count=0
    zero=exponent(0)
    assert zero==127
    # In units of 2^-133 every positive normal value is m * 2^(e-1).
    # For subnormals the unit is 2^-133, with m < 128.
    for w in range(1,0x7f80):
        e,m=divmod(w,128)
        x=((128+m)<<(e-1)) if e else m
        h=exponent(w)
        bound=127<<(h+6)
        assert 1<=h<=253 and 1<=254-h<=253
        assert x<=bound and (h==1 or x*2>bound)
        count+=1
    return count


if __name__=="__main__":
    print(verify())
