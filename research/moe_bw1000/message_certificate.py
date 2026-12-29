"""Independent CPU certificate for the BF16 peak example. Python 3 + NumPy."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from ffn_delta_bound import units
from ffn_deferred import round_even
from ffn_peak_message import COUNT,SPAN,ONE,aggregate,counts,pack128,unpack128


def proof():
    # Exact integer arithmetic in units of 2^-133. Scaling all values by
    # powers of two leaves ideal ratios invariant in this normal range.
    q=np.array([[round_even(units(g-d),units(g)) for d in range(2*SPAN+1)]
                for g in range(ONE,ONE+128)],dtype=np.int8)
    assert not q[:,1023:].any()
    c=np.tile(q,((COUNT+SPAN)//128,1))
    result=aggregate(c)
    assert result["single_peak"]==2045 and result["bits"]==1418
    result.update(bits_upper=13+8+127*11,
                  arithmetic="round_to_nearest_even(127*y/M) in exact integers",
                  positive_codes_sha256=hashlib.sha256(c.tobytes()).hexdigest())
    # Check a witness for every break at all 128 local peak mantissas
    # without using the last-difference optimization.
    classes,_=counts(c,COUNT,SPAN)
    for peak in range(128):
        # column m is the whole signature of local word L-m, m=0..1024
        g=np.arange(SPAN+1)[:,None]
        m=np.arange(SPAN+1)[None,:]
        sig=c[peak+g,g+m]
        tally=int(1+2*(sig[:,:-1]!=sig[:,1:]).any(axis=0).sum())
        assert classes[peak::128]==[tally]*(COUNT//128)
    for pos in range(128):
        maximum=ONE+pos
        for start in range(0,1025,127):
            words=[(maximum-min(SPAN,start+j))|((j&1)<<15) for j in range(127)]
            words.insert(pos,maximum|((pos&1)<<15))
            restored=unpack128(pack128(words))
            for old,new in zip(words,restored):
                if old!=new:
                    assert new==0 and maximum-(old&32767)>=1023
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    cert=proof()
    print("ideal RNE",cert["bits"],cert["bits_upper"],cert["class_histogram"])
    if a.out:
        a.out.write_text(json.dumps(cert,indent=1,allow_nan=False)+"\n",encoding="utf-8")
