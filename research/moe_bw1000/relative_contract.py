"""CPU-only exhaustive check of all M177 exponent offsets, both signs and modes."""


def proof():
    # Once the range check in ffn_relative.bounds has succeeded the code
    # depends on the relative BF16 word only. Check all exponents, including
    # carries into the next bin and the saturated top midpoint, in integers.
    count=0
    exact=[0,0]
    worst=[0,0]
    assert 127*128*768 < 2**24
    for exp in range(127-64,127+64):
        bias=(exp-17)*128
        for sign in (0,1):
            for raw in [0,*range(bias+128,bias+4096)]:
                assert 0<=raw<0x7f80
                delta=max(raw-bias,0)
                for rne in (0,1):
                    mag=min(2047,(delta+((delta>>1)&rne))>>1)
                    word=mag+(sign<<11)
                    assert 0<=word<4096 and (word>>11)==sign
                    got=2*(word&2047)+bias if word&2047 else 0
                    count+=1
                    if raw==got:
                        exact[rne]+=1
                        continue
                    assert raw>0 and abs(got-raw)==1 and (raw&1)
                    assert 0<(got>>7)<255
                    # Relative error is 1/(128+mantissa) even at a carry.
                    assert 128+(raw&127)>=129
                    if rne and delta!=4095:
                        assert (got&3)==0
                    else:
                        assert got<raw
                    worst[rne]=max(worst[rne],(1<<24)//(128+(raw&127)))
    assert worst==[(1<<24)//129]*2
    return dict(checked=count,exact=exact,denominator=129,biased_exp=[63,190])


if __name__=="__main__":
    print(proof())
