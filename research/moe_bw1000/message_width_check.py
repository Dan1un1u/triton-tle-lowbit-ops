"""M255. Standalone validation using NumPy CPU arithmetic; no accelerator needed."""
import json
from random import Random

from message_width import (LO,LIMIT,WIDTHS,codes,certificate,three_words,expand,
                           pack,unpack,recover)

def direct_sweep(width=256):
    """Independent oracle. Using FP32, compare integer proof across every peak."""
    import numpy as np
    delta=np.arange(1025,dtype=np.uint32)[None,:]
    tab=np.asarray([list(a) for a in codes()],dtype=np.int16)
    signs=(1,-1)
    n=0
    for start in range(LO<<7,LIMIT,width):
        h=np.arange(start,min(start+width,LIMIT),dtype=np.uint32)[:,None]
        y=((h-delta)<<16).view(np.float32)
        peak=(h<<16).view(np.float32)
        step=peak*np.float32(1./127.)
        ref=tab[h[:,0]&127]
        assert np.isfinite(step).all() and (step>0).all()
        for sign in signs:
            got=np.rint((np.float32(sign)*y)/step).astype(np.int16)
            assert np.array_equal(got,sign*ref)
            n+=got.size
    return dict(signed_pairs=n,step="FP32 peak times rounded FP32 reciprocal 127",
                operation="CPU FP32 divide and nearest even",mismatches=0)


def field_sweep():
    """Exercise every pivot, all distances in every other lane, and both signs."""
    h=0x4780
    n=0
    bit_cases=0
    for pivot in range(8):
        for other in range(8):
            if pivot==other:continue
            row=[h-1]*8
            row[pivot]=h
            for distance in range(1024):
                for sign in (0,32768):
                    row[other]=(h-distance)|sign
                    z=three_words(row)
                    assert expand(z)==row
                    n+=1
        for signs in range(256):
            row=[(h-42*(j!=pivot))|(((signs>>j)&1)<<15) for j in range(8)]
            x=three_words(row)
            assert (x[2]>>14)&7==pivot and x[2]>>17==h
            assert expand(x)==row
            bit_cases+=1
    return dict(pivot_distance_pairs=n,sign_patterns=bit_cases)


def fragments(seed=255):
    rng=Random(seed)
    checks=near=far=clipped=0
    for n in WIDTHS:
        cases=[]
        for h in (0,1,127,128,1023,1151,1152,0x3f80,0x7f7f):
            cases.extend([[h]*n, [h|32768]*n, [0]*(n-1)+[h]])
        for j in range(2048):
            h=rng.randrange(0,LIMIT)
            def magnitude():
                return rng.randrange(h+1) if j%2 else max(0,h-rng.randrange(1056))
            row=[magnitude()|(rng.getrandbits(1)<<15) for _ in range(n)]
            row[rng.randrange(n)]=h|(rng.getrandbits(1)<<15)
            cases.append(row)
        for row in cases:
            h=max(x&32767 for x in row)
            decoded=unpack(pack(row),n)
            assert h==max(x&32767 for x in decoded)
            for x,z in zip(row,decoded,strict=True):
                assert x>>15==z>>15
                assert (z&32767)==max(h-1023,x&32767)
                clipped+=int(x!=z)
            if n==8:assert expand(three_words(row))==decoded
            base=max(h,LO<<7)
            completions=[base,min(LIMIT-1,base+rng.randrange(1024)),LIMIT-1]
            if h==0:completions.append(0)
            for g in completions:
                assert recover(row,g)==recover(decoded,g)
                near+=g-h<1023
                far+=g-h>=1023
            checks+=1
    return dict(seed=seed,fragments=checks,within_window=near,zero_tail=far,
                changed_bf16_words=clipped,code_mismatches=0)


def result():
    return dict(bound=certificate(),oracle=direct_sweep(),fields=field_sweep(),messages=fragments())


if __name__=="__main__":
    if not __debug__:raise RuntimeError("run with assertions enabled")
    print(json.dumps(result(),indent=2,allow_nan=False))
