"""P127 with bidirectional power-of-two updates and a single INT32 numerator.

The upper envelope for 64-token pages is carried in scaled_anchor. This bounds
even rows where every weight rounds upward. KV, query shape and output are
identical to the floating guard. This experiment keeps actual S8*S8 SQMMA.
"""
from generate import replace

LOG126 = "6.977279923499916f"
LOG127 = "6.988684686772166f"


def bidirectional(s,sm,flag):
    n=int(flag[1:])
    assert n in (0,2,3,4,5)
    # Keep the vendor row-local maximum and 8-lane reduction. Reuse the
    # vector exp/sum tail while changing the coordinates of the numerator.
    start=sm.index("    // A row whose local maxima",sm.index("  step_uniform("))
    loop=sm.index("      MUTLASS_PRAGMA_UNROLL\n      for (int j = 0; j < size<1>(acc_qk_mn); j += 4)",start)
    reduce=sm.index("        for_each(make_seq<red_rank>",start)
    end=sm.index("        });",reduce)+len("        });")
    assert reduce<end<loop
    shift="""
    MUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < size<0>(acc_qk_mn); ++i) {
REDUCE
        const float last = row_max(i);
        const float hi = tile_max(i) * query_scales(i);
        float ub = scaled_anchor(i);
        if (ub==0.f) {
          row_max(i) = hi - LOG126;
        } else {
          const float delta = hi-last;
          if (delta>LOG126 || delta<FLOOR) {
            int e = int(__float_as_uint(ub)>>23)-127;
            int shift = max(min(e-15,0),int(ceilf(delta-LOG126)));
            float mult = exp2f(-float(shift));
            row_max(i) += float(shift);
            row_sum(i) *= mult;
            ub *= mult;
            correction(i) = mult;
          }
        }
        // In our units each S8 coefficient is at most 127. Given <512
        // pages the envelope cannot exceed 65536+512*128. The absolute
        // bound on the integer partial sum is < 131072*64*128 + rounding.
        scaled_anchor(i) = ub + 128.f;
    }
#endif
    MUTLASS_PRAGMA_UNROLL
    for (int i=0; i<size<0>(acc_qk_mn); ++i) {
      const Element query_scale = query_scales(i);
      const Element scale_max = row_max(i);
""".replace("REDUCE",sm[reduce:end]).replace("LOG126",LOG126).replace("FLOOR",f"{n}.f")
    sm=sm[:start]+shift+sm[loop:]
    s=replace(s,"maximum(i) * row_scales(i);","maximum(i) + "+LOG127+";")
    return s,sm
