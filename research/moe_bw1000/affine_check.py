"""M261. Exhaust the external half-precision dequantization only.

This does not apply to the BF16 intermediate used by the model. Run on
a CPU with NumPy. Device acceptance additionally requires the HIP sweep
and a byte-wise check on all four captures in ffn_wave_boundary.py.
"""
import json


def bound():
    # The reference exact real value is q*peak/127. In units of its
    # output binade (or the minimum subnormal spacing), its denominator
    # divides 127 since |q|<=127. Hence every possible midpoint is at
    # least 1/254 ulp away. The lower midpoint at a power of two is
    # farther away still. The step truncation drops two trailing bits.
    # Three RN32 operations and this truncation yield <10*2^-24 total
    # relative error. Each binade has magnitude below 2048 half ulps.
    assert 10*2048*254 < (1<<24)
    # 12582912 == 3 * 2^22. The truncated multiplier has <=22
    # significant bits so the subtractand can be formed exactly.
    assert (2**22-1)*3<2**24
    return {"max_half_ulp":10*2048/(1<<24),"min_midpoint_gap":1/254}


def exhaustive():
    import numpy as np
    count=0
    max_abs=0.
    q=np.arange(-127,128,dtype=np.float32)[None,:]
    origin=np.float32(12582912.)
    encoded=(origin+q).astype(np.float64)
    for start in range(1,31744,256):
        peak=np.arange(start,min(start+256,31744),dtype=np.uint16).view(np.float16)
        p=peak.astype(np.float32)[:,None]
        s=p*np.float32(1./127.)
        short=(s.view(np.uint32)&np.uint32(0xfffffffc)).view(np.float32)
        offset=short*origin
        assert np.array_equal(offset,short.astype(np.float64)*float(origin))
        # FP64 is exact here (24+22 bits), so this models both rounding
        # options of a fused recovery. Count signed zero as a bit pattern.
        exact=encoded*short.astype(np.float64)-offset
        expected=(q*s).astype(np.float16)
        for path in (exact,exact.astype(np.float32)):
            assert np.array_equal(path.astype(np.float16).view(np.uint16),expected.view(np.uint16))
        max_abs=max(max_abs,float(np.max(np.abs(exact-q*s))))
        count+=expected.size
    assert count==31743*255
    z=np.float32(0.)
    assert (origin*z-origin*z).astype(np.float16).view(np.uint16)==0
    return dict(**bound(),cases=count+1,errors=0,max_pre_round_abs=max_abs)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("run without -O")
    print(json.dumps(exhaustive(),allow_nan=False))
