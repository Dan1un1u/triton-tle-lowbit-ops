"""History-only variations on the validated 26th schedule. Keep the original EP14 tail."""
from generate import replace


def narrow(s,sm,flags):
    # q=round(p) fits signed s8 because each nonnegative element is at
    # most its lane sum. If the sum exceeds 127, target [32,64) instead.
    # At most 32768*127*127 fits in the signed accumulator. Shrink only.
    assert {"wide","fold","binary","pack4","anchor","postexp"}<=set(flags)
    s=replace(s,"maximum(i) + 8.f;","maximum(i) + 6.988684686772166f;")
    sm=replace(sm,"constexpr float limit = 448.f;","constexpr float limit = 127.f;")
    sm=replace(sm,"pv_rows(i,n) *= factor;",
               "pv_rows(i,n) = __float2int_rn(float(pv_rows(i,n)) * factor);")
    if "tight" in flags or "peak8" in flags:
        # Reuse one more code bit. Adding 2^17 to the positive FP32 bits
        # rounds the exponent up on [127,128) and its dyadic copies.
        s=replace(s,"fmaf(peak,row_scales(r),-5.f)","fmaf(peak,row_scales(r),-6.9f)")
        sm=replace(sm,"int shift = int(peak>>23) - 127 - 5;",
                   "int shift = int((peak+0x20000u)>>23) - 127 - 6;")
    if "peak8" in flags:
        # A large lane sum need not imply a large element. Recheck only
        # on the slow path, leaving the common loop free of a max reduction.
        sm=replace(sm,"unsigned peak = __float_as_uint(page_sum(i));",
                   """unsigned peak = 0;
        MUTE_UNROLL
        for (int j=0; j<size<1>(acc_qk_mn); ++j)
          peak = max(peak,__float_as_uint(acc_qk_mn(i,j)));""")
    return s,sm
